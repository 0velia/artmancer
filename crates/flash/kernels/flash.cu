// One attention kernel: bf16, heads of 128 numbers, no mask.

#include <cmath>
#include <cstdint>
#include <cstring>

#include "flash_fwd_launch_template.h"

// Strides count numbers, not bytes. The order is (batch, length, heads, 128).
struct Side {
    void *ptr;
    int64_t batch, row, head;
};

extern "C" void artmancer_flash(
    Side q, Side k, Side v, Side out, void *lse,
    int32_t batch, int32_t heads, int32_t kv_heads, int32_t q_len, int32_t k_len, void *stream
) {
    Flash_fwd_params params;
    memset(&params, 0, sizeof(params));

    params.q_ptr = q.ptr;
    params.k_ptr = k.ptr;
    params.v_ptr = v.ptr;
    params.o_ptr = out.ptr;
    params.softmax_lse_ptr = lse;
    params.q_batch_stride = q.batch;
    params.k_batch_stride = k.batch;
    params.v_batch_stride = v.batch;
    params.o_batch_stride = out.batch;
    params.q_row_stride = q.row;
    params.k_row_stride = k.row;
    params.v_row_stride = v.row;
    params.o_row_stride = out.row;
    params.q_head_stride = q.head;
    params.k_head_stride = k.head;
    params.v_head_stride = v.head;
    params.o_head_stride = out.head;

    params.b = batch;
    params.h = heads;
    params.h_k = kv_heads;
    params.h_h_k_ratio = heads / kv_heads;
    params.seqlen_q = q_len;
    params.seqlen_k = k_len;
    params.seqlen_q_rounded = (q_len + 127) / 128 * 128;
    params.seqlen_k_rounded = (k_len + 127) / 128 * 128;
    params.total_q = batch * q_len;
    params.d = 128;
    params.d_rounded = 128;

    params.scale_softmax = 1.f / std::sqrt(128.f);
    params.scale_softmax_log2 = params.scale_softmax * 1.44269504088896340736f; // log2(e)
    params.p_dropout = 1.f; // the part that is kept
    params.p_dropout_in_uint8_t = 255;
    params.rp_dropout = 1.f;
    params.scale_softmax_rp_dropout = params.scale_softmax;
    params.is_bf16 = true;
    params.window_size_left = -1;
    params.window_size_right = -1;
    params.is_seqlens_k_cumulative = true;
    params.num_splits = 1;

    run_mha_fwd_hdim128<cutlass::bfloat16_t, false>(params, reinterpret_cast<cudaStream_t>(stream));
}
