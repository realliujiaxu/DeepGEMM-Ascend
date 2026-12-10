"""Output-only tensor parallelism for eight data-parallel attention ranks."""
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch_npu


@dataclass
class DPAttentionOProjTP8:
    """Local weights for BF16 grouped wo_a and MXFP8 wo_b, in torch_npu GEMM layouts."""
    group: dist.ProcessGroup
    wa_kn: torch.Tensor
    wb_kn: torch.Tensor
    wb_scale: torch.Tensor
    bias: torch.Tensor | None = None

    @classmethod
    def from_weights(cls, config, wa, wb, scale, *, group, device, bias=None):
        """Shard logical checkpoint weights, or wo_b scales packed as in v41f_wv_o_proj.

        'scale' may be [H, G*R/64] packed int16, or checkpoint block scales
        (E8M0 byte codes or positive FP32 powers of two). Slice before device transfer.
        """
        config = getattr(config, 'text_config', config)
        groups, rank_dim, hidden = config.o_groups, config.o_lora_rank, config.hidden_size
        head_width = config.num_attention_heads * config.head_dim
        world = dist.get_world_size(group)
        if world != 8 or groups % world or head_width % groups:
            raise ValueError('OTP8 requires eight group members and whole output groups per rank')
        width, local_groups = head_width // groups, groups // world
        mid, local_mid = groups * rank_dim, local_groups * rank_dim
        if local_mid % 64 or wb.shape != (hidden, mid) or wb.dtype != torch.float8_e4m3fn:
            raise ValueError('Expected an E4M3 wo_b [hidden, groups*rank] with MX-pair-aligned shards')
        if wa.dtype != torch.bfloat16 or tuple(wa.shape) not in (
            (groups, rank_dim, width), (mid, width),
        ):
            raise ValueError('Expected grouped or flattened BF16 wo_a')
        if bias is not None and bias.shape != (hidden,):
            raise ValueError('wo_b bias must have one value per hidden output')
        rank = dist.get_rank(group)
        g0, k0 = rank * local_groups, rank * local_mid
        if wa.ndim == 2:
            local_a = wa[k0:k0 + local_mid].reshape(local_groups, rank_dim, width)
        else:
            local_a = wa[g0:g0 + local_groups]
        local_b = wb[:, k0:k0 + local_mid]
        if scale.dtype == torch.int16:
            if scale.shape != (hidden, mid // 64):
                raise ValueError('Expected two E8M0 scale bytes per int16')
            pairs = scale[:, k0 // 64:(k0 + local_mid) // 64].contiguous()
            codes = pairs.view(torch.uint8)
        else:
            quant = config.quantization_config
            block_n, block_k = quant['weight_block_size']
            if (block_n <= 0 or block_k <= 0 or block_k % 32 or local_mid % block_k
                    or scale.shape != ((hidden + block_n - 1) // block_n, mid // block_k)):
                raise ValueError('Checkpoint scale geometry does not align with the wo_b shard')
            block_sf = scale[:, k0 // block_k:(k0 + local_mid) // block_k].contiguous()
            if block_sf.dtype == torch.float32:
                exponent = torch.frexp(block_sf)[1] - 1
                if not ((block_sf == torch.exp2(exponent.float())) & (exponent >= -127)
                        & (exponent <= 127)).all().item():
                    raise ValueError('FP32 MX scales must be representable as E8M0')
                block_sf = (exponent + 127).to(torch.uint8)
            elif block_sf.dtype in (torch.uint8, torch.float8_e8m0fnu):
                block_sf = block_sf.view(torch.uint8)
            else:
                raise ValueError('Unsupported checkpoint scale dtype')
            codes = block_sf.repeat_interleave(block_n, dim=0)[:hidden].repeat_interleave(block_k // 32, dim=1)
        return cls(group, local_a.mT.contiguous().to(device), local_b.T.contiguous().to(device),
                   codes.reshape(hidden, local_mid // 64, 2).transpose(0, 1).contiguous().to(device),
                   bias.to(device) if bias is not None else None)

    def project_local(self, recv):
        """Compute this shard's contribution for all source ranks after all-to-all."""
        mid = torch_npu.npu_transpose_batchmatmul(
            recv.flatten(0, 1), self.wa_kn, perm_x1=(1, 0, 2), perm_x2=(0, 1, 2), perm_y=(1, 0, 2))
        q, sf = torch_npu.npu_dynamic_mx_quant(mid.flatten(1), dst_type=torch.float8_e4m3fn, scale_alg=1)
        return torch_npu.npu_quant_matmul(
            q, self.wb_kn, self.wb_scale, pertoken_scale=sf,
            pertoken_scale_dtype=torch_npu.float8_e8m0fnu, scale_dtype=torch_npu.float8_e8m0fnu,
            output_dtype=torch.bfloat16, group_sizes=[1, 1, 32])

    def __call__(self, x, t_pad):
        """Project this owner's [T_local,G,K] with a shared token count or graph bucket capacity."""
        local_groups, width, _ = self.wa_kn.shape
        t = x.shape[0]
        if (t_pad < t or x.shape != (t, 8 * local_groups, width) or x.dtype != torch.bfloat16
                or x.device != self.wa_kn.device):
            raise ValueError('Expected [T_local,G,K] BF16 activations within the shared capacity')
        # Use a nonempty HCCL message even in an all-empty step.
        capacity = max(1, t_pad)
        send = x.new_empty((8, capacity, local_groups, width))
        send[:, :t].copy_(x.reshape(t, 8, local_groups, width).transpose(0, 1))
        if t < capacity:
            send[:, t:].zero_()
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send, group=self.group)
        partial = self.project_local(recv)
        result = partial.new_empty((capacity, partial.shape[1]))
        dist.reduce_scatter_tensor(result, partial, op=dist.ReduceOp.SUM, group=self.group)
        owned = result[:t]
        return owned if self.bias is None else (owned + self.bias).to(owned.dtype)
