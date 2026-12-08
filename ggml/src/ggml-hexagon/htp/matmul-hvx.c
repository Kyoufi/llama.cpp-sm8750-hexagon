#include "matmul-hvx.h"
#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "hvx-mm-kernels-tiled.h"
#include "hvx-mm-kernels-float.h"

#define htp_matmul_preamble                                                          \
    struct htp_mm_context * mmctx                      = data;                       \
    struct htp_ops_context * octx                      = mmctx->octx;                \
    dma_queue * __attribute__((unused)) dma_q          = th->dma_q;                  \
    uint32_t __attribute__((unused)) src0_nrows_per_hvx = mmctx->src0_nrows_per_hvx; \
    htp_matmul_tensors_preamble;


struct htp_mm_context {
    const char * type;
    struct htp_ops_context * octx;
    const struct htp_tensor * act;
    const int32_t * ids_data;

    void (*vec_dot_1x1)(const uint32_t n, void * restrict s0,
         const void * restrict vx0,
         const void * restrict vy0, hvx_flat_store_1x1_fn_t store_1x1);

    void (*vec_dot_2x1)(const uint32_t n, void * restrict s0,
         const void * restrict vx0, const void * restrict vx1,
         const void * restrict vy0, hvx_flat_store_2x1_fn_t store_2x1);

    void (*vec_dot_2x2)(const uint32_t n, void * restrict s0, void * restrict s1,
         const void * restrict vx0, const void * restrict vx1,
         const void * restrict vy0, const void * restrict vy1, hvx_flat_store_2x1_fn_t store_2x1);

    void (*vec_dot_32x1)(const uint32_t n, void * restrict s,
         const void * restrict vx,
         const void * restrict vy, uint32_t valid_rows,
         const void * restrict sz, hvx_tiled_store_row_fn_t store_row);

    void (*vec_dot_32x2)(const uint32_t n, void * restrict s0, void * restrict s1,
         const void * restrict vx,
         const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows,
         const void * restrict sz0, const void * restrict sz1, hvx_tiled_store_row_fn_t store_row);

    void (*vec_dot_32x1_nx[HTP_OP_MAX_OUTPUTS])(const uint32_t n, void * restrict s,
         const void * restrict vx,
         const void * restrict vy, uint32_t valid_rows,
         const void * restrict sz, hvx_tiled_store_row_fn_t store_row);

    void (*vec_dot_32x2_nx[HTP_OP_MAX_OUTPUTS])(const uint32_t n, void * restrict s0, void * restrict s1,
         const void * restrict vx,
         const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows,
         const void * restrict sz0, const void * restrict sz1, hvx_tiled_store_row_fn_t store_row);

    hvx_tiled_store_row_fn_t store_row;
    hvx_flat_store_1x1_fn_t  flat_store_1x1;
    hvx_flat_store_2x1_fn_t  flat_store_2x1;

    // Precomputed values
    uint32_t src0_nrows_per_hvx;
    uint32_t src0_row_start;
    uint32_t src0_row_end;
    uint32_t src0_row_size_padded;
    uint32_t act_nrows;
    uint32_t cur_m_start;
    uint32_t cur_m_rows;

    struct fastdiv_values mm_div_ne12_ne1;
    struct fastdiv_values mm_div_ne1;
    struct fastdiv_values mm_div_r2;
    struct fastdiv_values mm_div_r3;
    struct fastdiv_values mm_div_ne11;

    // Precomputed block-parallel quantization values
    uint32_t          quant_ib_first[HTP_MAX_NHVX];
    uint32_t          quant_ib_last[HTP_MAX_NHVX];
    uint32_t          quant_r[HTP_MAX_NHVX];
    uint32_t          quant_c[HTP_MAX_NHVX];
    uint32_t          n_quant_tasks;
    uint32_t          n_quant_rows_per_hvx;

    // Fields for scattered mapping & HMX support in MUL_MAT_ID
    const uint32_t * matrix_row_counts;
    const struct mmid_row_mapping * matrix_rows;
    uint32_t mapping_stride;

    // Dynamic VTCM pointers allocated sequentially
    uint8_t * vtcm_src0;
    uint8_t * vtcm_act;
    uint8_t * vtcm_bias;
    float   * vtcm_scale;
    uint8_t * vtcm_dst;
    uint8_t * vtcm_act_raw;

    uint32_t scale_ct_stride;
    uint32_t scale_exp_stride;
    float  * vtcm_scales[HTP_OP_MAX_OUTPUTS];
    uint32_t scales_ct_stride[HTP_OP_MAX_OUTPUTS];
    uint32_t scales_exp_stride[HTP_OP_MAX_OUTPUTS];
    uint8_t  scales_scalar_exp[HTP_OP_MAX_OUTPUTS];

    // Cached strides
    uint32_t vtcm_src0_stride;
    uint32_t vtcm_act_stride;
    uint32_t vtcm_act_raw_stride;

    // Cached per-HVX VTCM sizes
    uint32_t vtcm_src0_size_per_hvx;
    uint32_t vtcm_act_size_per_hvx;
    uint32_t vtcm_dst_size_per_hvx;
};

static inline uint32_t hvx_mm_vtcm_tile_stride(int type, uint32_t tile_size, uint32_t padded_size) {
    if (type == HTP_TYPE_IQ4_NL || type == HTP_TYPE_Q4_0 || type == HTP_TYPE_Q8_0) {
        return tile_size; // 576B / 1088B -> triggers single contiguous 1D DMA burst!
    }
    return padded_size;
}
static inline uint32_t hvx_mm_dma_dst_stride(int type, uint32_t tile_size, uint32_t aligned_tile_size) {
    if (type == HTP_TYPE_IQ3_S) {
        return tile_size; // 480B 1D contiguous DMA burst; slot spacing stays 1024B so 2x512B vgather scratch at end of row never collides with next slot!
    }
    return aligned_tile_size;
}

static void hvx_mm_2d_tiled(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    htp_matmul_preamble;

    const uint32_t act_nrows = mmctx->cur_m_rows ? mmctx->cur_m_rows : (ne11 * ne12 * ne13);
    const uint32_t cur_m_start = mmctx->cur_m_start;

    const uint32_t src0_start_row = mmctx->src0_row_start + src0_nrows_per_hvx * ith;
    const uint32_t src0_end_row   = MIN(src0_start_row + src0_nrows_per_hvx, mmctx->src0_row_end);

    struct htp_thread_trace * tr = th->trace;

    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_prefetch = kparams->n_prefetch;
    assert(n_prefetch >= 2 && n_prefetch <= HTP_MM_MAX_PREFETCH && (n_prefetch & (n_prefetch - 1)) == 0);
    (void) n_prefetch;

    const size_t dst_row_size  = nb1;
    const size_t act_stride = mmctx->vtcm_act_stride;
    const uint32_t dst_elem_size  = (dst->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);

    uint8_t * restrict vtcm_dst_ptr  = mmctx->vtcm_dst  + mmctx->vtcm_dst_size_per_hvx  * ith;
    uint8_t * restrict vtcm_src0_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_hvx * ith;
    uint8_t * restrict act_data = mmctx->vtcm_act;

    const dma_addr_t src0_row = src0->data;

    const uint32_t tile_size = kparams->tile_size;
    const uint32_t aligned_tile_size = hvx_mm_vtcm_tile_stride(src0->type, tile_size, kparams->aligned_tile_size);

    uint32_t n_k_tiles_w = ne00 / htp_tensor_get_tile_k(src0->type);
    uint32_t tile_row_stride = n_k_tiles_w * tile_size;

    uint32_t ct_start = src0_start_row / 32;
    uint32_t ct_end   = (src0_end_row + 31) / 32;

    if (src0_start_row >= src0_end_row) {
        return;
    }

    const uint32_t tile_row_transfer_size_aligned = n_k_tiles_w * aligned_tile_size;
    const uint32_t slot_dst_bytes = act_nrows * 128u;
    const uint32_t n_dst_slots    = (act_nrows <= 8u && slot_dst_bytes > 0u) ? (uint32_t) (mmctx->vtcm_dst_size_per_hvx / slot_dst_bytes) : 0u;
    const uint32_t eff_p          = MIN(MIN(n_prefetch, n_dst_slots), 8u);

    if (act_nrows <= 8u && eff_p >= 2u) {
        uint8_t  q_kind[64];
        uint32_t q_head = 0, q_tail = 0;
        uint32_t push_ct = ct_start;
        for (uint32_t d = 0; d < eff_p && push_ct < ct_end; d++, push_ct++) {
            dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + (size_t) d * tile_row_transfer_size_aligned,
                           src0_row + (dma_addr_t) push_ct * tile_row_stride),
                           hvx_mm_dma_dst_stride(src0->type, tile_size, aligned_tile_size), tile_size, tile_size, n_k_tiles_w);
            q_kind[q_tail++ & 63u] = 0;
        }
        uint32_t wslot = 0, dslot = 0;
        for (uint32_t ct = ct_start; ct < ct_end; ct++) {
            while (q_head != q_tail && q_kind[q_head & 63u] == 1) { dma_queue_pop(dma_q); q_head++; }
            const uint8_t * w_tile = (void *) dma_queue_pop(dma_q).dst;
            q_head++;
            const float * w_scale_ptr = mmctx->vtcm_scale ? (mmctx->vtcm_scale + (size_t) ct * mmctx->scale_ct_stride) : NULL;
            int valid_rows = (int) ne0 - (int) (ct * 32);
            valid_rows = MIN(32, MAX(0, valid_rows));
            const size_t ct_dst_off = (size_t) ct * 32 * dst_elem_size;
            const size_t row_bytes  = (size_t) valid_rows * dst_elem_size;
            uint8_t * dst_base_slot = vtcm_dst_ptr + (size_t) dslot * slot_dst_bytes;

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ct);
            uint32_t r = 0;
            for (; r + 1 < act_nrows; r += 2) {
                mmctx->vec_dot_32x2(ne10, dst_base_slot + (size_t) r * 128u, dst_base_slot + (size_t) (r + 1) * 128u,
                                    w_tile, act_data + (size_t) r * act_stride, act_data + (size_t) (r + 1) * act_stride,
                                    valid_rows, w_scale_ptr, w_scale_ptr, mmctx->store_row);
            }
            for (; r < act_nrows; ++r) {
                mmctx->vec_dot_32x1(ne10, dst_base_slot + (size_t) r * 128u,
                                    w_tile, act_data + (size_t) r * act_stride,
                                    valid_rows, w_scale_ptr, mmctx->store_row);
            }
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ct);

            const dma_addr_t dst_addr = dst->data + (dma_addr_t) cur_m_start * dst_row_size + ct_dst_off;
            dma_queue_push(dma_q, dma_make_data(dst_addr, dst_base_slot), dst_row_size, 128, row_bytes, act_nrows);
            q_kind[q_tail++ & 63u] = 1;
            if (++dslot == eff_p) dslot = 0;

            if (push_ct < ct_end) {
                dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + (size_t) wslot * tile_row_transfer_size_aligned,
                               src0_row + (dma_addr_t) push_ct * tile_row_stride),
                               hvx_mm_dma_dst_stride(src0->type, tile_size, aligned_tile_size), tile_size, tile_size, n_k_tiles_w);
                q_kind[q_tail++ & 63u] = 0;
                push_ct++;
                if (++wslot == eff_p) wslot = 0;
            }
        }
        while (q_head != q_tail) { dma_queue_pop(dma_q); q_head++; }
        return;
    }

    dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr, src0_row + (dma_addr_t) ct_start * tile_row_stride),
                   hvx_mm_dma_dst_stride(src0->type, tile_size, aligned_tile_size), tile_size, tile_size, n_k_tiles_w);

    for (uint32_t ct = ct_start; ct < ct_end; ct++) {
        const uint8_t * w_tile = (void *) dma_queue_pop(dma_q).dst;
        const float * w_scale_ptr = mmctx->vtcm_scale ? (mmctx->vtcm_scale + (size_t) ct * mmctx->scale_ct_stride) : NULL;

        int valid_rows = (int)ne0 - (int)(ct * 32);
        valid_rows = MIN(32, MAX(0, valid_rows));
        const size_t ct_dst_off  = (size_t) ct * 32 * dst_elem_size;
        const size_t row_bytes   = (size_t) valid_rows * dst_elem_size;

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ct);
        for (uint32_t m0 = 0; m0 < act_nrows; m0 += 32) {
            const uint32_t m_cnt = MIN(32u, act_nrows - m0);
            uint32_t r = 0;
            for (; r + 1 < m_cnt; r += 2) {
                const uint8_t * restrict act_col0 = (const uint8_t *) (act_data + (m0 + r + 0) * act_stride);
                const uint8_t * restrict act_col1 = (const uint8_t *) (act_data + (m0 + r + 1) * act_stride);
                void * dst_ptr0 = vtcm_dst_ptr + (size_t) (r + 0) * 128;
                void * dst_ptr1 = vtcm_dst_ptr + (size_t) (r + 1) * 128;
                mmctx->vec_dot_32x2(ne10, dst_ptr0, dst_ptr1, w_tile, act_col0, act_col1, valid_rows, w_scale_ptr, w_scale_ptr, mmctx->store_row);
            }
            for (; r < m_cnt; ++r) {
                const uint8_t * restrict act_col = (const uint8_t *) (act_data + (m0 + r) * act_stride);
                void * dst_ptr = vtcm_dst_ptr + (size_t) r * 128;
                mmctx->vec_dot_32x1(ne10, dst_ptr, w_tile, act_col, valid_rows, w_scale_ptr, mmctx->store_row);
            }
            const dma_addr_t dst_addr = dst->data + (dma_addr_t) (cur_m_start + m0) * dst_row_size + ct_dst_off;
            dma_queue_push(dma_q, dma_make_data(dst_addr, vtcm_dst_ptr), dst_row_size, 128, row_bytes, m_cnt);
            dma_queue_pop(dma_q);
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ct);

        if (ct + 1 < ct_end) {
            dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr, src0_row + (dma_addr_t) (ct + 1) * tile_row_stride),
                           hvx_mm_dma_dst_stride(src0->type, tile_size, aligned_tile_size), tile_size, tile_size, n_k_tiles_w);
        }
    }
}

static void hvx_mv_2d_tiled(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    htp_matmul_preamble;

    const uint32_t src0_start_row = mmctx->src0_row_start + src0_nrows_per_hvx * ith;
    const uint32_t src0_end_row   = MIN(src0_start_row + src0_nrows_per_hvx, mmctx->src0_row_end);

    struct htp_thread_trace * tr = th->trace;

    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_prefetch = kparams->n_prefetch;
    assert(n_prefetch >= 2 && n_prefetch <= HTP_MM_MAX_PREFETCH && (n_prefetch & (n_prefetch - 1)) == 0);

    const uint32_t dst_elem_size  = (dst->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);
    const uint32_t bias_elem_size = (bias && bias->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);

    uint8_t * vtcm_dst_ptr  = mmctx->vtcm_dst + mmctx->vtcm_dst_size_per_hvx * ith;
    uint8_t * vtcm_src0_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_hvx * ith;
    uint8_t * act_data = mmctx->vtcm_act;

    float * tmp = (float *) vtcm_dst_ptr;

    const dma_addr_t src0_row = src0->data;

    const uint8_t * restrict act_col = (const uint8_t *) act_data;

    const uint32_t tile_size = kparams->tile_size;
    const uint32_t aligned_tile_size = hvx_mm_vtcm_tile_stride(src0->type, tile_size, kparams->aligned_tile_size);

    uint32_t n_k_tiles_w = ne00 / htp_tensor_get_tile_k(src0->type);
    uint32_t tile_row_stride = n_k_tiles_w * tile_size;
    uint32_t tile_row_transfer_size_aligned = n_k_tiles_w * aligned_tile_size;

    uint32_t ct_start = src0_start_row / 32;
    uint32_t ct_end   = (src0_end_row + 31) / 32;

    uint32_t push_ct = ct_start;
    if (src0_start_row < src0_end_row) {
        if (bias) {
            uint8_t * vtcm_bias_ptr = mmctx->vtcm_bias + (size_t) src0_start_row * bias_elem_size;
            const dma_addr_t bias_addr = bias->data + (size_t) src0_start_row * bias_elem_size;
            int slice_size = (int)MIN(src0_end_row, ne0) - (int)src0_start_row;
            if (slice_size > 0) {
                const size_t slice_bytes = (size_t) slice_size * bias_elem_size;
                dma_queue_push(dma_q, dma_make_data(vtcm_bias_ptr, bias_addr),
                               slice_bytes, slice_bytes, slice_bytes, 1);
                dma_queue_pop(dma_q);
            }
        }
        for (uint32_t d = 0; d < n_prefetch && push_ct < ct_end; d++, push_ct++) {
            dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + d * tile_row_transfer_size_aligned,
                           src0_row + push_ct * tile_row_stride), hvx_mm_dma_dst_stride(src0->type, tile_size, aligned_tile_size), tile_size, tile_size, n_k_tiles_w);
        }
    }

    if (src0_start_row >= src0_end_row) {
        return;
    }

    const hvx_tiled_store_row_fn_t vec_store = mmctx->vtcm_scale ? hvx_tiled_store_row_f32_scale : hvx_tiled_store_row_f32_none;

    for (uint32_t ct = ct_start; ct < ct_end; ct++) {
        const uint8_t * w_tile = (void *) dma_queue_pop(dma_q).dst;
        const float * w_scale_ptr = mmctx->vtcm_scale ? (mmctx->vtcm_scale + (size_t) ct * mmctx->scale_ct_stride) : NULL;

        float * dst_ptr = &tmp[ct * 32 - src0_start_row];
        int valid_rows = (int)ne0 - (int)(ct * 32);
        valid_rows = MIN(32, MAX(0, valid_rows));

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ct);
        mmctx->vec_dot_32x1(ne10, dst_ptr, w_tile, act_col, valid_rows, w_scale_ptr, vec_store);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ct);

        if (push_ct < ct_end) {
            dma_queue_push(dma_q, dma_make_data(w_tile, src0_row + push_ct * tile_row_stride),
                           hvx_mm_dma_dst_stride(src0->type, tile_size, aligned_tile_size), tile_size, tile_size, n_k_tiles_w);
            push_ct++;
        }
    }

    const uint32_t end_row = (uint32_t) MIN(src0_end_row, ne0);
    if (end_row > src0_start_row) {
        const uint32_t copy_cnt = end_row - src0_start_row;
        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ct_end);
        const hvx_tiled_store_row_fn_t store_row = mmctx->store_row;
        const uint8_t * bias_in = bias ? (mmctx->vtcm_bias + (size_t) src0_start_row * bias_elem_size) : NULL;
        if (bias_in) {
            for (uint32_t c = 0; c < copy_cnt; c += 32) {
                const uint32_t valid_c = MIN(32u, copy_cnt - c);
                HVX_Vector v_sum = *(const HVX_UVector *) (tmp + c);
                store_row(vtcm_dst_ptr + (size_t) c * dst_elem_size, valid_c, v_sum, bias_in + (size_t) c * bias_elem_size);
            }
        } else if (dst_elem_size != sizeof(float)) {
            for (uint32_t c = 0; c < copy_cnt; c += 32) {
                const uint32_t valid_c = MIN(32u, copy_cnt - c);
                HVX_Vector v_sum = *(const HVX_UVector *) (tmp + c);
                store_row(vtcm_dst_ptr + (size_t) c * dst_elem_size, valid_c, v_sum, NULL);
            }
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ct_end);
        dma_sync_write(dma_q, dst->data + (size_t) src0_start_row * dst_elem_size,
                       vtcm_dst_ptr, (size_t) copy_cnt * dst_elem_size);
    }
}

static void hvx_mm_nx_2d_tiled(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct htp_mm_context * mmctx = data;
    struct htp_ops_context * octx = mmctx->octx;
    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_weights = kparams->n_weights;

    const struct htp_tensor * restrict act = octx->src[n_weights]; /* x */
    const uint32_t ne10 = act->ne[0];
    const uint32_t act_nrows = act->ne[1] * act->ne[2] * act->ne[3];
    const size_t act_stride = mmctx->vtcm_act_stride;

    uint8_t * restrict vtcm_weight_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_hvx * ith;
    uint8_t * restrict vtcm_dst_ptr    = mmctx->vtcm_dst  + mmctx->vtcm_dst_size_per_hvx  * ith;
    uint8_t * restrict act_data        = mmctx->vtcm_act;

    struct htp_thread_trace * tr = th->trace;
    const uint32_t n_prefetch = kparams->n_prefetch;
    assert(n_prefetch >= 2 && n_prefetch <= HTP_MM_MAX_PREFETCH && (n_prefetch & (n_prefetch - 1)) == 0);

    for (uint32_t widx = 0; widx < n_weights; widx++) {
        const struct htp_tensor * restrict src_w = octx->src[widx];
        const struct htp_tensor * restrict dst   = octx->dsts[widx];
        if (!src_w || !dst) continue;
        dma_queue * dma_q = th->dma_q;

        const uint32_t tile_size = htp_tensor_get_tile_size(src_w->type);
        const uint32_t aligned_tile_size = hvx_mm_vtcm_tile_stride(src_w->type, tile_size, htp_tensor_get_tile_padded_size(src_w->type));
        const uint32_t ne00 = src_w->ne[0];
        const uint32_t ne01 = src_w->ne[1];
        const size_t dst_row_size = dst->nb[1];
        const uint32_t dst_elem_size = (dst->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);
        const float * w_scale_base = mmctx->vtcm_scales[widx];
        const uint32_t w_scale_ct_stride = mmctx->scales_ct_stride[widx];
        const hvx_tiled_store_row_fn_t store_row = w_scale_base
            ? resolve_hvx_tiled_store_row_scaled_fn(dst_elem_size, false)
            : resolve_hvx_tiled_store_row_fn(dst_elem_size, false, sizeof(float));
        const dma_addr_t src_w_row = src_w->data;

        const uint32_t n_k_tiles_w = ne00 / htp_tensor_get_tile_k(src_w->type);
        const uint32_t tile_row_stride = n_k_tiles_w * tile_size;
        const uint32_t tile_row_transfer_size_aligned = n_k_tiles_w * aligned_tile_size;

        uint32_t src0_start_row = 0;
        uint32_t src0_end_row   = ne01;
        if (octx->ctx->mdev.count > 1) {
            const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(ne01, 32,
                                                         octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
            src0_start_row = range.start;
            src0_end_row   = range.start + range.count;
        }

        const uint32_t nrows = src0_end_row - src0_start_row;
        uint32_t src0_nrows_per_hvx = fastdiv(nrows + nth - 1, &octx->n_hvx_div);
        src0_nrows_per_hvx = hex_round_up(src0_nrows_per_hvx, 32);

        const uint32_t start_row = src0_start_row + src0_nrows_per_hvx * ith;
        const uint32_t end_row   = MIN(start_row + src0_nrows_per_hvx, src0_end_row);
        if (start_row >= end_row) continue;

        uint32_t ct_start = start_row / 32;
        uint32_t ct_end   = (end_row + 31) / 32;

        if (act_nrows == 1) {
            uint32_t push_ct = ct_start;
            for (uint32_t d = 0; d < n_prefetch && push_ct < ct_end; d++, push_ct++) {
                dma_queue_push(dma_q, dma_make_data(vtcm_weight_ptr + d * tile_row_transfer_size_aligned,
                                src_w_row + (dma_addr_t) push_ct * tile_row_stride), hvx_mm_dma_dst_stride(src_w->type, tile_size, aligned_tile_size), tile_size, tile_size, n_k_tiles_w);
            }

            for (uint32_t ct = ct_start; ct < ct_end; ct++) {
                const uint8_t * w_tile = (void *) dma_queue_pop(dma_q).dst;
                const float * w_scale_ptr = w_scale_base ? (w_scale_base + (size_t) ct * w_scale_ct_stride) : NULL;
                int valid_rows = (int)dst->ne[0] - (int)(ct * 32);
                valid_rows = MIN(32, MAX(0, valid_rows));

                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ct);
                void * dst_ptr = vtcm_dst_ptr + (size_t) (ct - ct_start) * 32 * dst_elem_size;
                mmctx->vec_dot_32x1_nx[widx](ne10, dst_ptr, w_tile, act_data, valid_rows, w_scale_ptr, store_row);
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ct);

                if (push_ct < ct_end) {
                    dma_queue_push(dma_q, dma_make_data(w_tile, src_w_row + (dma_addr_t) push_ct * tile_row_stride),
                                    hvx_mm_dma_dst_stride(src_w->type, tile_size, aligned_tile_size), tile_size, tile_size, n_k_tiles_w);
                    push_ct++;
                }
            }
            const size_t copy_bytes = (size_t) (MIN(end_row, dst->ne[0]) - start_row) * dst_elem_size;
            dma_sync_write(dma_q, dst->data + (size_t) start_row * dst_elem_size, vtcm_dst_ptr, copy_bytes);
        } else if (act_nrows <= 8u && (mmctx->vtcm_dst_size_per_hvx / (act_nrows * 128u)) >= 2u && n_prefetch >= 2u) {
            const uint32_t slot_dst_bytes = act_nrows * 128u;
            const uint32_t eff_p          = MIN(MIN(n_prefetch, (uint32_t) (mmctx->vtcm_dst_size_per_hvx / slot_dst_bytes)), 8u);
            uint8_t  q_kind[64];
            uint32_t q_head = 0, q_tail = 0;
            uint32_t push_ct = ct_start;
            for (uint32_t d = 0; d < eff_p && push_ct < ct_end; d++, push_ct++) {
                dma_queue_push(dma_q, dma_make_data(vtcm_weight_ptr + (size_t) d * tile_row_transfer_size_aligned,
                               src_w_row + (dma_addr_t) push_ct * tile_row_stride),
                               hvx_mm_dma_dst_stride(src_w->type, tile_size, aligned_tile_size), tile_size, tile_size, n_k_tiles_w);
                q_kind[q_tail++ & 63u] = 0;
            }
            uint32_t wslot = 0, dslot = 0;
            for (uint32_t ct = ct_start; ct < ct_end; ct++) {
                while (q_head != q_tail && q_kind[q_head & 63u] == 1) { dma_queue_pop(dma_q); q_head++; }
                const uint8_t * w_tile = (void *) dma_queue_pop(dma_q).dst;
                q_head++;
                const float * w_scale_ptr = w_scale_base ? (w_scale_base + (size_t) ct * w_scale_ct_stride) : NULL;
                int valid_rows = (int) dst->ne[0] - (int) (ct * 32);
                valid_rows = MIN(32, MAX(0, valid_rows));
                const size_t ct_dst_off = (size_t) ct * 32 * dst_elem_size;
                const size_t row_bytes  = (size_t) valid_rows * dst_elem_size;
                uint8_t * dst_base_slot = vtcm_dst_ptr + (size_t) dslot * slot_dst_bytes;

                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ct);
                uint32_t r = 0;
                for (; r + 1 < act_nrows; r += 2) {
                    mmctx->vec_dot_32x2_nx[widx](ne10, dst_base_slot + (size_t) r * 128u, dst_base_slot + (size_t) (r + 1) * 128u,
                                                 w_tile, act_data + (size_t) r * act_stride, act_data + (size_t) (r + 1) * act_stride,
                                                 valid_rows, w_scale_ptr, w_scale_ptr, store_row);
                }
                for (; r < act_nrows; ++r) {
                    mmctx->vec_dot_32x1_nx[widx](ne10, dst_base_slot + (size_t) r * 128u,
                                                 w_tile, act_data + (size_t) r * act_stride,
                                                 valid_rows, w_scale_ptr, store_row);
                }
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ct);

                const dma_addr_t dst_addr = dst->data + ct_dst_off;
                dma_queue_push(dma_q, dma_make_data(dst_addr, dst_base_slot), dst_row_size, 128, row_bytes, act_nrows);
                q_kind[q_tail++ & 63u] = 1;
                if (++dslot == eff_p) dslot = 0;

                if (push_ct < ct_end) {
                    dma_queue_push(dma_q, dma_make_data(vtcm_weight_ptr + (size_t) wslot * tile_row_transfer_size_aligned,
                                   src_w_row + (dma_addr_t) push_ct * tile_row_stride),
                                   hvx_mm_dma_dst_stride(src_w->type, tile_size, aligned_tile_size), tile_size, tile_size, n_k_tiles_w);
                    q_kind[q_tail++ & 63u] = 0;
                    push_ct++;
                    if (++wslot == eff_p) wslot = 0;
                }
            }
            while (q_head != q_tail) { dma_queue_pop(dma_q); q_head++; }
        } else {
            dma_queue_push(dma_q, dma_make_data(vtcm_weight_ptr, src_w_row + (dma_addr_t) ct_start * tile_row_stride),
                           hvx_mm_dma_dst_stride(src_w->type, tile_size, aligned_tile_size), tile_size, tile_size, n_k_tiles_w);

            for (uint32_t ct = ct_start; ct < ct_end; ct++) {
                const uint8_t * w_tile = (void *) dma_queue_pop(dma_q).dst;
                const float * w_scale_ptr = w_scale_base ? (w_scale_base + (size_t) ct * w_scale_ct_stride) : NULL;
                int valid_rows = (int)dst->ne[0] - (int)(ct * 32);
                valid_rows = MIN(32, MAX(0, valid_rows));
                const size_t ct_dst_off = (size_t) ct * 32 * dst_elem_size;
                const size_t row_bytes  = (size_t) valid_rows * dst_elem_size;

                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ct);
                for (uint32_t m0 = 0; m0 < act_nrows; m0 += 32) {
                    const uint32_t m_cnt = MIN(32u, act_nrows - m0);
                    uint32_t r = 0;
                    for (; r + 1 < m_cnt; r += 2) {
                        const uint8_t * restrict act_col0 = (const uint8_t *) (act_data + (m0 + r + 0) * act_stride);
                        const uint8_t * restrict act_col1 = (const uint8_t *) (act_data + (m0 + r + 1) * act_stride);
                        void * dst_ptr0 = vtcm_dst_ptr + (size_t) (r + 0) * 128;
                        void * dst_ptr1 = vtcm_dst_ptr + (size_t) (r + 1) * 128;
                        mmctx->vec_dot_32x2_nx[widx](ne10, dst_ptr0, dst_ptr1, w_tile, act_col0, act_col1, valid_rows, w_scale_ptr, w_scale_ptr, store_row);
                    }
                    for (; r < m_cnt; ++r) {
                        const uint8_t * restrict act_col = (const uint8_t *) (act_data + (m0 + r) * act_stride);
                        void * dst_ptr = vtcm_dst_ptr + (size_t) r * 128;
                        mmctx->vec_dot_32x1_nx[widx](ne10, dst_ptr, w_tile, act_col, valid_rows, w_scale_ptr, store_row);
                    }
                    const dma_addr_t dst_addr = dst->data + (dma_addr_t) m0 * dst_row_size + ct_dst_off;
                    dma_queue_push(dma_q, dma_make_data(dst_addr, vtcm_dst_ptr), dst_row_size, 128, row_bytes, m_cnt);
                    dma_queue_pop(dma_q);
                }
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ct);

                if (ct + 1 < ct_end) {
                    dma_queue_push(dma_q, dma_make_data(vtcm_weight_ptr, src_w_row + (dma_addr_t) (ct + 1) * tile_row_stride),
                                   hvx_mm_dma_dst_stride(src_w->type, tile_size, aligned_tile_size), tile_size, tile_size, n_k_tiles_w);
                }
            }
        }
    }
}

static void hvx_mm_transfer_act(
    struct htp_ops_context * octx,
    const struct htp_mm_kernel_params * kparams,
    const struct htp_tensor * act,
    uint8_t * dst_base,
    size_t dst_row_size,
    uint32_t m_start,
    uint32_t m_rows
) {
    if (m_rows == 0) {
        return;
    }

    dma_queue * dma_q = octx->ctx->dma[0];
    const uint32_t ne0 = act->ne[0];
    const size_t elem_size = (act->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);
    const size_t row_bytes = ne0 * elem_size;
    const size_t act_nb1 = act->nb[1];
    const dma_addr_t act_base = act->data;

    const bool is_contiguous = (act->nb[2] == act->ne[1] * act_nb1) &&
                               (act->nb[3] == act->ne[2] * act->nb[2]);

    if (is_contiguous) {
        const dma_addr_t src_addr = act_base + m_start * act_nb1;
        dma_queue_push(dma_q, dma_make_data(dst_base, src_addr),
                       dst_row_size, act_nb1, row_bytes, m_rows);
        dma_queue_pop(dma_q);
    } else {
        const uint32_t ne12_ne1 = act->ne[2] * act->ne[1];
        for (uint32_t ir = 0; ir < m_rows; ++ir) {
            const uint32_t ir1 = m_start + ir;
            const uint32_t i13 = fastdiv(ir1, &kparams->div_ne12_ne1);
            const uint32_t rem = ir1 - i13 * ne12_ne1;
            const uint32_t i12 = fastdiv(rem, &kparams->div_ne1);
            const uint32_t i11 = rem - i12 * act->ne[1];
            const dma_addr_t row_src = act_base + (i11 * act->nb[1] +
                                                   i12 * act->nb[2] +
                                                   i13 * act->nb[3]);
            uint8_t * row_dst = dst_base + ir * dst_row_size;
            dma_queue_push(dma_q, dma_make_data(row_dst, row_src),
                           dst_row_size, act_nb1, row_bytes, 1);
            dma_queue_pop(dma_q);
        }
    }

    if (dst_row_size > row_bytes) {
        struct htp_thread_trace * tr = &octx->ctx->trace[0];
        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_PREP, (uint16_t) m_start);
        const uint32_t pad_elems = (dst_row_size - row_bytes) / elem_size;
        if (elem_size == sizeof(float)) {
            for (uint32_t ir = 0; ir < m_rows; ++ir) {
                hvx_splat_f32_u(dst_base + ir * dst_row_size + row_bytes, 0.0f, pad_elems);
            }
        } else {
            for (uint32_t ir = 0; ir < m_rows; ++ir) {
                hvx_splat_f16_u(dst_base + ir * dst_row_size + row_bytes, (_Float16) 0.0f, pad_elems);
            }
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_PREP, (uint16_t) m_start);
    }
}

#define QUANTIZE_IMPL(name, log_name, kernel_fn, dst_row_size_expr)                                        \
static void name(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {               \
    (void) nth;                                                                                            \
    struct htp_mm_context * mmctx = data;                                                                  \
    const struct htp_tensor * src = mmctx->act;                                                            \
    const uint32_t ne0 = src->ne[0];                                                                       \
    const uint32_t nrows = mmctx->cur_m_rows ? mmctx->cur_m_rows : mmctx->act_nrows;                       \
    const uint32_t nrows_per_hvx = mmctx->n_quant_rows_per_hvx;                                            \
                                                                                                           \
    const uint32_t ir_first = nrows_per_hvx * ith;                                                         \
    if (ir_first >= nrows) {                                                                               \
        return;                                                                                            \
    }                                                                                                      \
                                                                                                           \
    struct htp_thread_trace * tr = th->trace;                                                              \
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_QUANT, ir_first);                                        \
                                                                                                           \
    uint8_t * restrict dst = mmctx->vtcm_act;                                                              \
    const uint32_t ir_last = MIN(ir_first + nrows_per_hvx, nrows);                                         \
    const size_t raw_row_size = mmctx->vtcm_act_raw_stride;                                                \
    const size_t dst_row_size = (dst_row_size_expr);                                                       \
                                                                                                           \
    const uint8_t * restrict src_data = (const uint8_t *) mmctx->vtcm_act_raw + (raw_row_size * ir_first); \
    uint8_t * restrict dst_data = (uint8_t *) dst + (dst_row_size * ir_first);                             \
    kernel_fn(src_data, dst_data, NULL, ne0, ir_last - ir_first, raw_row_size, dst_row_size);              \
                                                                                                           \
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_QUANT, ir_first);                                         \
}

QUANTIZE_IMPL(quantize_f32_q8_0_tiled,     "quantize-f32-q8_0_tiled",     quantize_f32_q8_0_tiled_kernel,     htp_mm_q8_0_tiled_row_size(ne0))
QUANTIZE_IMPL(quantize_f32_q8_1_tiled,     "quantize-f32-q8_1_tiled",     quantize_f32_q8_1_tiled_kernel,     htp_mm_q8_1_tiled_row_size(ne0))
QUANTIZE_IMPL(quantize_f32_q8_1_s16_tiled, "quantize-f32-q8_1_s16_tiled", quantize_f32_q8_1_s16_tiled_kernel, htp_mm_q8_1_tiled_row_size(ne0))
QUANTIZE_IMPL(quantize_f16_q8_0_tiled,     "quantize-f16-q8_0_tiled",     quantize_f16_q8_0_tiled_kernel,     htp_mm_q8_0_tiled_row_size(ne0))
QUANTIZE_IMPL(quantize_f16_q8_1_tiled,     "quantize-f16-q8_1_tiled",     quantize_f16_q8_1_tiled_kernel,     htp_mm_q8_1_tiled_row_size(ne0))
QUANTIZE_IMPL(quantize_f16_q8_1_s16_tiled, "quantize-f16-q8_1_s16_tiled", quantize_f16_q8_1_s16_tiled_kernel, htp_mm_q8_1_tiled_row_size(ne0))
QUANTIZE_IMPL(quantize_f32_f16_tiled,      "quantize-f32-f16_tiled",      quantize_f32_f16_tiled_kernel,      htp_mm_f16_tiled_row_size(ne0))
QUANTIZE_IMPL(quantize_f16_f16_tiled,      "quantize-f16-f16_tiled",      quantize_f16_f16_tiled_kernel,      htp_mm_f16_tiled_row_size(ne0))
QUANTIZE_IMPL(quantize_f16_f32,            "quantize-f16-f32",            quantize_f16_f32_kernel,            mmctx->vtcm_act_stride)
QUANTIZE_IMPL(quantize_f32_f16,            "quantize-f32-f16",            quantize_f32_f16_kernel,            mmctx->vtcm_act_stride)
QUANTIZE_IMPL(quantize_f16_f16,            "quantize-f16-f16",            quantize_f16_f16_kernel,            mmctx->vtcm_act_stride)

static void quantize_f32_q8_0_tiled_block(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    struct htp_mm_context * mmctx = data;
    if (mmctx->quant_ib_first[ith] >= mmctx->quant_ib_last[ith]) {
        return;
    }
    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);

    const struct htp_tensor * src = mmctx->act;

    quantize_f32_q8_0_tiled_block_kernel(
        (const float *) mmctx->vtcm_act_raw,
        mmctx->vtcm_act,
        NULL,
        src->ne[0],
        mmctx->quant_ib_first[ith],
        mmctx->quant_ib_last[ith],
        mmctx->vtcm_act_raw_stride,
        htp_mm_q8_0_tiled_row_size(src->ne[0]),
        mmctx->quant_r[ith],
        mmctx->quant_c[ith]
    );

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);
}

static void quantize_f32_q8_1_tiled_block(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    struct htp_mm_context * mmctx = data;
    if (mmctx->quant_ib_first[ith] >= mmctx->quant_ib_last[ith]) {
        return;
    }
    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);

    const struct htp_tensor * src = mmctx->act;

    quantize_f32_q8_1_tiled_block_kernel(
        (const float *) mmctx->vtcm_act_raw,
        mmctx->vtcm_act,
        NULL,
        src->ne[0],
        mmctx->quant_ib_first[ith],
        mmctx->quant_ib_last[ith],
        mmctx->vtcm_act_raw_stride,
        htp_mm_q8_1_tiled_row_size(src->ne[0]),
        mmctx->quant_r[ith],
        mmctx->quant_c[ith]
    );

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);
}

static void quantize_f32_q8_1_s16_tiled_block(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    struct htp_mm_context * mmctx = data;
    if (mmctx->quant_ib_first[ith] >= mmctx->quant_ib_last[ith]) {
        return;
    }
    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);

    const struct htp_tensor * src = mmctx->act;

    quantize_f32_q8_1_s16_tiled_block_kernel(
        (const float *) mmctx->vtcm_act_raw,
        mmctx->vtcm_act,
        NULL,
        src->ne[0],
        mmctx->quant_ib_first[ith],
        mmctx->quant_ib_last[ith],
        mmctx->vtcm_act_raw_stride,
        htp_mm_q8_1_tiled_row_size(src->ne[0]),
        mmctx->quant_r[ith],
        mmctx->quant_c[ith]
    );

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);
}

static void quantize_f32_f16_tiled_block(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    struct htp_mm_context * mmctx = data;
    if (mmctx->quant_ib_first[ith] >= mmctx->quant_ib_last[ith]) {
        return;
    }
    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);

    const struct htp_tensor * src = mmctx->act;

    quantize_f32_f16_tiled_block_kernel(
        (const float *) mmctx->vtcm_act_raw,
        mmctx->vtcm_act,
        NULL,
        src->ne[0],
        mmctx->quant_ib_first[ith],
        mmctx->quant_ib_last[ith],
        mmctx->vtcm_act_raw_stride,
        htp_mm_f16_tiled_row_size(src->ne[0]),
        mmctx->quant_r[ith],
        mmctx->quant_c[ith]
    );

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);
}

static void quantize_f16_f16_tiled_block(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    struct htp_mm_context * mmctx = data;
    if (mmctx->quant_ib_first[ith] >= mmctx->quant_ib_last[ith]) {
        return;
    }
    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);

    const struct htp_tensor * src = mmctx->act;

    quantize_f16_f16_tiled_block_kernel(
        (const __fp16 *) mmctx->vtcm_act_raw,
        mmctx->vtcm_act,
        NULL,
        src->ne[0],
        mmctx->quant_ib_first[ith],
        mmctx->quant_ib_last[ith],
        mmctx->vtcm_act_raw_stride,
        htp_mm_f16_tiled_row_size(src->ne[0]),
        mmctx->quant_r[ith],
        mmctx->quant_c[ith]
    );

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);
}

static void quantize_f16_q8_0_tiled_block(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    struct htp_mm_context * mmctx = data;
    if (mmctx->quant_ib_first[ith] >= mmctx->quant_ib_last[ith]) {
        return;
    }
    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);

    const struct htp_tensor * src = mmctx->act;

    quantize_f16_q8_0_tiled_block_kernel(
        (const __fp16 *) mmctx->vtcm_act_raw,
        mmctx->vtcm_act,
        NULL,
        src->ne[0],
        mmctx->quant_ib_first[ith],
        mmctx->quant_ib_last[ith],
        mmctx->vtcm_act_raw_stride,
        htp_mm_q8_0_tiled_row_size(src->ne[0]),
        mmctx->quant_r[ith],
        mmctx->quant_c[ith]
    );

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);
}

static void quantize_f16_q8_1_tiled_block(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    struct htp_mm_context * mmctx = data;
    if (mmctx->quant_ib_first[ith] >= mmctx->quant_ib_last[ith]) {
        return;
    }
    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);

    const struct htp_tensor * src = mmctx->act;

    quantize_f16_q8_1_tiled_block_kernel(
        (const __fp16 *) mmctx->vtcm_act_raw,
        mmctx->vtcm_act,
        NULL,
        src->ne[0],
        mmctx->quant_ib_first[ith],
        mmctx->quant_ib_last[ith],
        mmctx->vtcm_act_raw_stride,
        htp_mm_q8_1_tiled_row_size(src->ne[0]),
        mmctx->quant_r[ith],
        mmctx->quant_c[ith]
    );

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);
}

static void quantize_f16_q8_1_s16_tiled_block(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    struct htp_mm_context * mmctx = data;
    if (mmctx->quant_ib_first[ith] >= mmctx->quant_ib_last[ith]) {
        return;
    }
    struct htp_thread_trace * tr = th->trace;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);

    const struct htp_tensor * src = mmctx->act;

    quantize_f16_q8_1_s16_tiled_block_kernel(
        (const __fp16 *) mmctx->vtcm_act_raw,
        mmctx->vtcm_act,
        NULL,
        src->ne[0],
        mmctx->quant_ib_first[ith],
        mmctx->quant_ib_last[ith],
        mmctx->vtcm_act_raw_stride,
        htp_mm_q8_1_tiled_row_size(src->ne[0]),
        mmctx->quant_r[ith],
        mmctx->quant_c[ith]
    );

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);
}

static inline work_queue_func_t htp_mm_act_quant_row_func(int weight_type, int act_type) {
    const bool act_f16 = (act_type == HTP_TYPE_F16);
    switch (htp_mm_get_hvx_act_format(weight_type)) {
        case HTP_MM_HVX_ACT_F16:      return act_f16 ? quantize_f16_f16_tiled      : quantize_f32_f16_tiled;
        case HTP_MM_HVX_ACT_Q8_1_S16: return act_f16 ? quantize_f16_q8_1_s16_tiled : quantize_f32_q8_1_s16_tiled;
        case HTP_MM_HVX_ACT_Q8_1:     return act_f16 ? quantize_f16_q8_1_tiled     : quantize_f32_q8_1_tiled;
        case HTP_MM_HVX_ACT_Q8_0:     return act_f16 ? quantize_f16_q8_0_tiled     : quantize_f32_q8_0_tiled;
    }
    return act_f16 ? quantize_f16_q8_0_tiled : quantize_f32_q8_0_tiled;
}

static inline work_queue_func_t htp_mm_act_quant_block_func(int weight_type, int act_type) {
    const bool act_f16 = (act_type == HTP_TYPE_F16);
    switch (htp_mm_get_hvx_act_format(weight_type)) {
        case HTP_MM_HVX_ACT_F16:      return act_f16 ? quantize_f16_f16_tiled_block      : quantize_f32_f16_tiled_block;
        case HTP_MM_HVX_ACT_Q8_1_S16: return act_f16 ? quantize_f16_q8_1_s16_tiled_block : quantize_f32_q8_1_s16_tiled_block;
        case HTP_MM_HVX_ACT_Q8_1:     return act_f16 ? quantize_f16_q8_1_tiled_block     : quantize_f32_q8_1_tiled_block;
        case HTP_MM_HVX_ACT_Q8_0:     return act_f16 ? quantize_f16_q8_0_tiled_block     : quantize_f32_q8_0_tiled_block;
    }
    return act_f16 ? quantize_f16_q8_0_tiled_block : quantize_f32_q8_0_tiled_block;
}

static void hvx_mm_4d_tiled(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    htp_matmul_preamble;

    const uint32_t cur_m_rows = mmctx->cur_m_rows ? mmctx->cur_m_rows : (ne11 * ne12 * ne13);
    const uint32_t cur_m_start = mmctx->cur_m_start;

    const uint32_t src0_start_row = mmctx->src0_row_start + src0_nrows_per_hvx * ith;
    const uint32_t src0_end_row   = MIN(src0_start_row + src0_nrows_per_hvx, mmctx->src0_row_end);

    struct htp_thread_trace * tr = th->trace;

    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_prefetch = kparams->n_prefetch;
    assert(n_prefetch >= 2 && n_prefetch <= HTP_MM_MAX_PREFETCH && (n_prefetch & (n_prefetch - 1)) == 0);
    (void) n_prefetch;

    const size_t dst_row_size = nb1;
    const size_t act_stride = mmctx->vtcm_act_stride;
    const uint32_t dst_elem_size = (dst->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);

    uint8_t * restrict vtcm_src0_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_hvx * ith;
    uint8_t * restrict act_data = mmctx->vtcm_act;

    const uint32_t tile_size = kparams->tile_size;
    const uint32_t aligned_tile_size = hvx_mm_vtcm_tile_stride(src0->type, tile_size, kparams->aligned_tile_size);

    const uint32_t n_k_tiles_w = ne00 / htp_tensor_get_tile_k(src0->type);
    const uint32_t tile_row_stride = n_k_tiles_w * tile_size;
    const uint32_t src0_slice_stride = ((ne01 + 31) / 32) * tile_row_stride;

    const uint32_t ct_start = src0_start_row / 32;
    const uint32_t ct_end   = (src0_end_row + 31) / 32;

    if (src0_start_row >= src0_end_row || cur_m_rows == 0) {
        return;
    }

    const uint32_t total_batches = ne12 * ne13;
    const uint32_t b_start = fastdiv(cur_m_start, &kparams->div_ne1);
    uint32_t b_end = fastdiv(cur_m_start + cur_m_rows + ne11 - 1, &kparams->div_ne1);
    b_end = MIN(b_end, total_batches);

    uint32_t b_grp_start = b_start;
    while (b_grp_start < b_end) {
        const uint32_t b3 = fastdiv(b_grp_start, &kparams->div_ne12);
        const uint32_t b2 = b_grp_start - b3 * ne12;
        const uint32_t i02 = fastdiv(b2, &kparams->div_r2);
        const uint32_t i03 = fastdiv(b3, &kparams->div_r3);

        uint32_t b_grp_end = b_grp_start + 1;
        while (b_grp_end < b_end) {
            const uint32_t cur_b3 = fastdiv(b_grp_end, &kparams->div_ne12);
            const uint32_t cur_b2 = b_grp_end - cur_b3 * ne12;
            const uint32_t cur_i02 = fastdiv(cur_b2, &kparams->div_r2);
            const uint32_t cur_i03 = fastdiv(cur_b3, &kparams->div_r3);
            if (cur_i02 != i02 || cur_i03 != i03) {
                break;
            }
            b_grp_end++;
        }

        const uint32_t slice_idx = i03 * ne02 + i02;
        const dma_addr_t src0_slice = src0->data + (dma_addr_t) slice_idx * src0_slice_stride;

        uint8_t * restrict vtcm_dst_ptr = mmctx->vtcm_dst + mmctx->vtcm_dst_size_per_hvx * ith;

        dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr, src0_slice + (dma_addr_t) ct_start * tile_row_stride),
                       hvx_mm_dma_dst_stride(src0->type, tile_size, aligned_tile_size), tile_size, tile_size, n_k_tiles_w);

        for (uint32_t ct = ct_start; ct < ct_end; ct++) {
            const uint8_t * w_tile = (void *) dma_queue_pop(dma_q).dst;
            const float * w_scale_ptr = mmctx->vtcm_scale ? (mmctx->vtcm_scale + (size_t) ct * mmctx->scale_ct_stride) : NULL;

            int valid_rows = (int)ne0 - (int)(ct * 32);
            valid_rows = MIN(32, MAX(0, valid_rows));
            const size_t ct_dst_off = (size_t) ct * 32 * dst_elem_size;
            const size_t row_bytes  = (size_t) valid_rows * dst_elem_size;

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ct);
            for (uint32_t b = b_grp_start; b < b_grp_end; b++) {
                const uint32_t b_m_start = b * ne11;
                const uint32_t m_first = MAX(cur_m_start, b_m_start);
                const uint32_t m_last  = MIN(cur_m_start + cur_m_rows, b_m_start + ne11);
                if (m_first >= m_last) continue;

                const uint32_t cur_b3 = fastdiv(b, &kparams->div_ne12);
                const uint32_t cur_b2 = b - cur_b3 * ne12;
                const dma_addr_t dst_batch_base = dst->data + (dma_addr_t) cur_b2 * nb2 + (dma_addr_t) cur_b3 * nb3;

                const uint32_t chunk_m_offset = m_first - cur_m_start;
                const uint32_t dst_m_offset   = m_first - b_m_start;
                const uint32_t batch_nrows    = m_last - m_first;

                for (uint32_t m0 = 0; m0 < batch_nrows; m0 += 32) {
                    const uint32_t m_cnt = MIN(32u, batch_nrows - m0);
                    uint32_t r = 0;
                    for (; r + 1 < m_cnt; r += 2) {
                        const uint8_t * restrict act_col0 = (const uint8_t *) (act_data + (chunk_m_offset + m0 + r + 0) * act_stride);
                        const uint8_t * restrict act_col1 = (const uint8_t *) (act_data + (chunk_m_offset + m0 + r + 1) * act_stride);
                        void * dst_ptr0 = vtcm_dst_ptr + (size_t) (r + 0) * 128;
                        void * dst_ptr1 = vtcm_dst_ptr + (size_t) (r + 1) * 128;
                        mmctx->vec_dot_32x2(ne10, dst_ptr0, dst_ptr1, w_tile, act_col0, act_col1, valid_rows, w_scale_ptr, w_scale_ptr, mmctx->store_row);
                    }
                    for (; r < m_cnt; ++r) {
                        const uint8_t * restrict act_col = (const uint8_t *) (act_data + (chunk_m_offset + m0 + r) * act_stride);
                        void * dst_ptr = vtcm_dst_ptr + (size_t) r * 128;
                        mmctx->vec_dot_32x1(ne10, dst_ptr, w_tile, act_col, valid_rows, w_scale_ptr, mmctx->store_row);
                    }
                    const dma_addr_t dst_addr = dst_batch_base + (dma_addr_t) (dst_m_offset + m0) * dst_row_size + ct_dst_off;
                    dma_queue_push(dma_q, dma_make_data(dst_addr, vtcm_dst_ptr), dst_row_size, 128, row_bytes, m_cnt);
                    dma_queue_pop(dma_q);
                }
            }
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ct);

            if (ct + 1 < ct_end) {
                dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr, src0_slice + (dma_addr_t) (ct + 1) * tile_row_stride),
                               hvx_mm_dma_dst_stride(src0->type, tile_size, aligned_tile_size), tile_size, tile_size, n_k_tiles_w);
            }
        }
        b_grp_start = b_grp_end;
    }
}

static void hvx_mm_2d_flat(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    htp_matmul_preamble;

    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_prefetch = kparams->n_prefetch;
    assert(n_prefetch >= 2 && n_prefetch <= HTP_MM_MAX_PREFETCH && (n_prefetch & (n_prefetch - 1)) == 0);
    (void) n_prefetch;

    const uint32_t act_nrows = mmctx->cur_m_rows ? mmctx->cur_m_rows : mmctx->act_nrows;
    const uint32_t cur_m_start = mmctx->cur_m_start;

    const uint32_t src0_start_row  = mmctx->src0_row_start + src0_nrows_per_hvx * ith;
    const uint32_t src0_end_row    = MIN(src0_start_row + src0_nrows_per_hvx, mmctx->src0_row_end);
    const uint32_t src0_end_row_x2 = src0_start_row + ((src0_end_row - src0_start_row) & ~1U);

    struct htp_thread_trace * tr = th->trace;

    const size_t dst_row_size  = nb1;
    const size_t src0_row_size = nb01;
    const uint32_t dst_elem_size = (dst->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);

    const size_t src0_stride = mmctx->vtcm_src0_stride;
    const size_t act_stride = mmctx->vtcm_act_stride;

    // Per-HVX VTCMs for all tensors
    uint8_t * restrict vtcm_dst_ptr  = mmctx->vtcm_dst  + mmctx->vtcm_dst_size_per_hvx  * ith;
    uint8_t * restrict vtcm_src0_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_hvx * ith;
    uint8_t * restrict act_data      = mmctx->vtcm_act;

    const dma_addr_t src0_row = src0->data;


    if (src0_start_row >= src0_end_row) {
        return;
    }

    if (src0_start_row < src0_end_row_x2) {
        dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr, src0_row + (dma_addr_t) src0_start_row * src0_row_size),
                       src0_stride, src0_row_size, src0_row_size, 2);
    }

    // Process src0 rows
    for (uint32_t ir0 = src0_start_row; ir0 < src0_end_row_x2; ir0 += 2) {
        const uint8_t * ss0 = (void *) dma_queue_pop(dma_q).dst;
        const size_t ir0_dst_off = (size_t) ir0 * dst_elem_size;

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ir0);
        for (uint32_t m0 = 0; m0 < act_nrows; m0 += 32) {
            const uint32_t m_cnt = MIN(32u, act_nrows - m0);
            uint32_t r = 0;
            for (; r + 1 < m_cnt; r += 2) {
                const uint8_t * restrict act_col0 = (const uint8_t *) (act_data + (m0 + r + 0) * act_stride);
                const uint8_t * restrict act_col1 = (const uint8_t *) (act_data + (m0 + r + 1) * act_stride);
                void * dst_ptr0 = vtcm_dst_ptr + (size_t) (r + 0) * 16;
                void * dst_ptr1 = vtcm_dst_ptr + (size_t) (r + 1) * 16;
                mmctx->vec_dot_2x2(ne00, dst_ptr0, dst_ptr1, ss0, ss0 + src0_stride, act_col0, act_col1, mmctx->flat_store_2x1);
            }
            for (; r < m_cnt; ++r) {
                const uint8_t * restrict act_col = (const uint8_t *) (act_data + (m0 + r) * act_stride);
                void * dst_ptr = vtcm_dst_ptr + (size_t) r * 16;
                mmctx->vec_dot_2x1(ne00, dst_ptr, ss0, ss0 + src0_stride, act_col, mmctx->flat_store_2x1);
            }
            const dma_addr_t dst_addr = dst->data + (dma_addr_t) (cur_m_start + m0) * dst_row_size + ir0_dst_off;
            dma_queue_push(dma_q, dma_make_data(dst_addr, vtcm_dst_ptr), dst_row_size, 16, 2u * dst_elem_size, m_cnt);
            dma_queue_pop(dma_q);
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ir0);

        if (ir0 + 2 < src0_end_row_x2) {
            dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr, src0_row + (dma_addr_t) (ir0 + 2) * src0_row_size),
                           src0_stride, src0_row_size, src0_row_size, 2);
        }
    }

    // Process the last row (if any)
    if (src0_end_row != src0_end_row_x2) {
        const uint32_t ir0 = src0_end_row_x2;
        const size_t ir0_dst_off = (size_t) ir0 * dst_elem_size;
        dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr, src0_row + (dma_addr_t) ir0 * src0_row_size),
                       src0_stride, src0_row_size, src0_row_size, 1);
        const uint8_t * ss0 = (void *) dma_queue_pop(dma_q).dst;

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ir0);
        for (uint32_t m0 = 0; m0 < act_nrows; m0 += 32) {
            const uint32_t m_cnt = MIN(32u, act_nrows - m0);
            for (uint32_t r = 0; r < m_cnt; ++r) {
                const uint8_t * restrict act_col = (const uint8_t *) (act_data + (m0 + r) * act_stride);
                void * dst_ptr = vtcm_dst_ptr + (size_t) r * 16;
                mmctx->vec_dot_1x1(ne00, dst_ptr, ss0, act_col, mmctx->flat_store_1x1);
            }
            const dma_addr_t dst_addr = dst->data + (dma_addr_t) (cur_m_start + m0) * dst_row_size + ir0_dst_off;
            dma_queue_push(dma_q, dma_make_data(dst_addr, vtcm_dst_ptr), dst_row_size, 16, dst_elem_size, m_cnt);
            dma_queue_pop(dma_q);
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ir0);
    }
}

static void hvx_mv_2d_flat(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    htp_matmul_preamble;

    const uint32_t src0_start_row = mmctx->src0_row_start + src0_nrows_per_hvx * ith;
    const uint32_t src0_end_row   = MIN(src0_start_row + src0_nrows_per_hvx, mmctx->src0_row_end);

    struct htp_thread_trace * tr = th->trace;

    const size_t src0_row_size = nb01;
    const uint32_t dst_elem_size  = (dst->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);
    const uint32_t bias_elem_size = (bias && bias->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);

    const size_t src0_stride = mmctx->vtcm_src0_stride;

    // Per-HVX VTCMs for all tensors
    uint8_t * vtcm_dst_ptr  = mmctx->vtcm_dst  + mmctx->vtcm_dst_size_per_hvx  * ith;
    uint8_t * vtcm_src0_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_hvx * ith;
    uint8_t * act_data      = mmctx->vtcm_act;

    float * tmp = (float *) vtcm_dst_ptr;

    const dma_addr_t src0_row = src0->data;
    const uint8_t * restrict act_col = (const uint8_t *) act_data;

    const uint32_t src0_end_row_x2 = src0_start_row + ((src0_end_row - src0_start_row) & ~1U);

    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_prefetch = kparams->n_prefetch;
    assert(n_prefetch >= 2 && n_prefetch <= HTP_MM_MAX_PREFETCH && (n_prefetch & (n_prefetch - 1)) == 0);
    const uint32_t prefetch_mask = n_prefetch - 1;

    // Prefill vtcm with 2x src0 rows
    if (src0_start_row < src0_end_row) {
        if (bias) {
            uint8_t * vtcm_bias_ptr = mmctx->vtcm_bias + (size_t) src0_start_row * bias_elem_size;
            const dma_addr_t bias_addr = bias->data + (size_t) src0_start_row * bias_elem_size;
            int slice_size = (int)src0_end_row - (int)src0_start_row;
            if (slice_size > 0) {
                const size_t slice_bytes = (size_t) slice_size * bias_elem_size;
                dma_queue_push(dma_q, dma_make_data(vtcm_bias_ptr, bias_addr),
                               slice_bytes, slice_bytes, slice_bytes, 1);
                dma_queue_pop(dma_q);
            }
        }
        for (uint32_t ir0 = src0_start_row; ir0 < src0_end_row_x2; ir0 += 2) {
            const uint32_t is0 = (ir0 - src0_start_row);
            if (is0 >= n_prefetch) {
                break;
            }
            dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + is0 * src0_stride, src0_row + ir0 * src0_row_size),
                           src0_stride, src0_row_size, src0_row_size, 2);
        }
    }


    if (src0_start_row >= src0_end_row) {
        return;
    }

    // Process src0 rows
    for (uint32_t ir0 = src0_start_row; ir0 < src0_end_row_x2; ir0 += 2) {
        const uint8_t * ss0 = (void *) dma_queue_pop(dma_q).dst;
        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ir0);
        mmctx->vec_dot_2x1(ne00, &tmp[ir0 - src0_start_row], ss0, ss0 + src0_stride, act_col, hvx_flat_store_2x1_f32);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ir0);

        // Prefetch next (n + vtcm_nrows) row
        const uint32_t pr0 = (ir0 + n_prefetch);
        const uint32_t is0 = (pr0 - src0_start_row) & prefetch_mask;
        if (pr0 < src0_end_row_x2) {
            dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + is0 * src0_stride, src0_row + pr0 * src0_row_size),
                           src0_stride, src0_row_size, src0_row_size, 2);
        }
    }

    // Process the last row (if any)
    if (src0_end_row != src0_end_row_x2) {
        const uint32_t ir0 = src0_end_row_x2;
        const uint32_t is0 = (ir0 - src0_start_row) & prefetch_mask;
        dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + is0 * src0_stride, src0_row + ir0 * src0_row_size),
                       src0_stride, src0_row_size, src0_row_size, 1);
        const uint8_t * ss0 = (void *) dma_queue_pop(dma_q).dst;
        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ir0);
        mmctx->vec_dot_1x1(ne00, &tmp[ir0 - src0_start_row], ss0, act_col, hvx_flat_store_1x1_f32);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ir0);
    }

    if (src0_end_row > src0_start_row) {
        const uint32_t copy_cnt = src0_end_row - src0_start_row;
        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, src0_end_row);
        const hvx_tiled_store_row_fn_t store_row = mmctx->store_row;
        const uint8_t * bias_in = bias ? (mmctx->vtcm_bias + (size_t) src0_start_row * bias_elem_size) : NULL;
        if (bias_in) {
            for (uint32_t c = 0; c < copy_cnt; c += 32) {
                const uint32_t valid_c = MIN(32u, copy_cnt - c);
                HVX_Vector v_sum = *(const HVX_UVector *) (tmp + c);
                store_row(vtcm_dst_ptr + (size_t) c * dst_elem_size, valid_c, v_sum, bias_in + (size_t) c * bias_elem_size);
            }
        } else if (dst_elem_size != sizeof(float)) {
            for (uint32_t c = 0; c < copy_cnt; c += 32) {
                const uint32_t valid_c = MIN(32u, copy_cnt - c);
                HVX_Vector v_sum = *(const HVX_UVector *) (tmp + c);
                store_row(vtcm_dst_ptr + (size_t) c * dst_elem_size, valid_c, v_sum, NULL);
            }
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, src0_end_row);
        dma_sync_write(dma_q, dst->data + (size_t) src0_start_row * dst_elem_size,
                       vtcm_dst_ptr, (size_t) copy_cnt * dst_elem_size);
    }
}

static void hvx_mm_4d_flat(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    htp_matmul_preamble;

    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_prefetch = kparams->n_prefetch;
    assert(n_prefetch >= 2 && n_prefetch <= HTP_MM_MAX_PREFETCH && (n_prefetch & (n_prefetch - 1)) == 0);
    (void) n_prefetch;

    const uint32_t cur_m_rows = mmctx->cur_m_rows ? mmctx->cur_m_rows : (ne11 * ne12 * ne13);
    const uint32_t cur_m_start = mmctx->cur_m_start;

    const uint32_t src0_start_row  = mmctx->src0_row_start + src0_nrows_per_hvx * ith;
    const uint32_t src0_end_row    = MIN(src0_start_row + src0_nrows_per_hvx, mmctx->src0_row_end);
    const uint32_t src0_end_row_x2 = src0_start_row + ((src0_end_row - src0_start_row) & ~1U);

    struct htp_thread_trace * tr = th->trace;

    const size_t dst_row_size  = nb1;
    const size_t src0_row_size = nb01;
    const size_t src0_stride = mmctx->vtcm_src0_stride;
    const size_t act_stride  = mmctx->vtcm_act_stride;
    const uint32_t dst_elem_size = (dst->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);

    uint8_t * restrict vtcm_src0_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_hvx * ith;
    uint8_t * restrict act_data      = mmctx->vtcm_act;


    if (src0_start_row >= src0_end_row || cur_m_rows == 0) {
        return;
    }

    const uint32_t total_batches = ne12 * ne13;
    const uint32_t b_start = fastdiv(cur_m_start, &kparams->div_ne1);
    uint32_t b_end = fastdiv(cur_m_start + cur_m_rows + ne11 - 1, &kparams->div_ne1);
    b_end = MIN(b_end, total_batches);

    uint32_t b_grp_start = b_start;
    while (b_grp_start < b_end) {
        const uint32_t b3 = fastdiv(b_grp_start, &kparams->div_ne12);
        const uint32_t b2 = b_grp_start - b3 * ne12;
        const uint32_t i02 = fastdiv(b2, &kparams->div_r2);
        const uint32_t i03 = fastdiv(b3, &kparams->div_r3);

        uint32_t b_grp_end = b_grp_start + 1;
        while (b_grp_end < b_end) {
            const uint32_t cur_b3 = fastdiv(b_grp_end, &kparams->div_ne12);
            const uint32_t cur_b2 = b_grp_end - cur_b3 * ne12;
            const uint32_t cur_i02 = fastdiv(cur_b2, &kparams->div_r2);
            const uint32_t cur_i03 = fastdiv(cur_b3, &kparams->div_r3);
            if (cur_i02 != i02 || cur_i03 != i03) {
                break;
            }
            b_grp_end++;
        }

        const dma_addr_t src0_row = src0->data + ((dma_addr_t) i02 * nb02 + (dma_addr_t) i03 * nb03);
        uint8_t * restrict vtcm_dst_ptr = mmctx->vtcm_dst + mmctx->vtcm_dst_size_per_hvx * ith;

        if (src0_start_row < src0_end_row_x2) {
            dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr, src0_row + (dma_addr_t) src0_start_row * src0_row_size),
                           src0_stride, src0_row_size, src0_row_size, 2);
        }

        for (uint32_t ir0 = src0_start_row; ir0 < src0_end_row_x2; ir0 += 2) {
            const uint8_t * ss0 = (void *) dma_queue_pop(dma_q).dst;
            const size_t ir0_dst_off = (size_t) ir0 * dst_elem_size;

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ir0);
            for (uint32_t b = b_grp_start; b < b_grp_end; b++) {
                const uint32_t b_m_start = b * ne11;
                const uint32_t m_first = MAX(cur_m_start, b_m_start);
                const uint32_t m_last  = MIN(cur_m_start + cur_m_rows, b_m_start + ne11);
                if (m_first >= m_last) continue;

                const uint32_t cur_b3 = fastdiv(b, &kparams->div_ne12);
                const uint32_t cur_b2 = b - cur_b3 * ne12;
                const dma_addr_t dst_batch_base = dst->data + (dma_addr_t) cur_b2 * nb2 + (dma_addr_t) cur_b3 * nb3;

                const uint32_t chunk_m_offset = m_first - cur_m_start;
                const uint32_t dst_m_offset   = m_first - b_m_start;
                const uint32_t batch_nrows    = m_last - m_first;

                for (uint32_t m0 = 0; m0 < batch_nrows; m0 += 32) {
                    const uint32_t m_cnt = MIN(32u, batch_nrows - m0);
                    uint32_t r = 0;
                    for (; r + 1 < m_cnt; r += 2) {
                        const uint8_t * restrict act_col0 = (const uint8_t *) (act_data + (chunk_m_offset + m0 + r + 0) * act_stride);
                        const uint8_t * restrict act_col1 = (const uint8_t *) (act_data + (chunk_m_offset + m0 + r + 1) * act_stride);
                        void * dst_ptr0 = vtcm_dst_ptr + (size_t) (r + 0) * 16;
                        void * dst_ptr1 = vtcm_dst_ptr + (size_t) (r + 1) * 16;
                        mmctx->vec_dot_2x2(ne00, dst_ptr0, dst_ptr1, ss0, ss0 + src0_stride, act_col0, act_col1, mmctx->flat_store_2x1);
                    }
                    for (; r < m_cnt; ++r) {
                        const uint8_t * restrict act_col = (const uint8_t *) (act_data + (chunk_m_offset + m0 + r) * act_stride);
                        void * dst_ptr = vtcm_dst_ptr + (size_t) r * 16;
                        mmctx->vec_dot_2x1(ne00, dst_ptr, ss0, ss0 + src0_stride, act_col, mmctx->flat_store_2x1);
                    }
                    const dma_addr_t dst_addr = dst_batch_base + (dma_addr_t) (dst_m_offset + m0) * dst_row_size + ir0_dst_off;
                    dma_queue_push(dma_q, dma_make_data(dst_addr, vtcm_dst_ptr), dst_row_size, 16, 2u * dst_elem_size, m_cnt);
                    dma_queue_pop(dma_q);
                }
            }
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ir0);

            if (ir0 + 2 < src0_end_row_x2) {
                dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr, src0_row + (dma_addr_t) (ir0 + 2) * src0_row_size),
                               src0_stride, src0_row_size, src0_row_size, 2);
            }
        }

        if (src0_end_row != src0_end_row_x2) {
            const uint32_t ir0 = src0_end_row_x2;
            const size_t ir0_dst_off = (size_t) ir0 * dst_elem_size;
            dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr, src0_row + (dma_addr_t) ir0 * src0_row_size),
                           src0_stride, src0_row_size, src0_row_size, 1);
            const uint8_t * ss0 = (void *) dma_queue_pop(dma_q).dst;

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ir0);
            for (uint32_t b = b_grp_start; b < b_grp_end; b++) {
                const uint32_t b_m_start = b * ne11;
                const uint32_t m_first = MAX(cur_m_start, b_m_start);
                const uint32_t m_last  = MIN(cur_m_start + cur_m_rows, b_m_start + ne11);
                if (m_first >= m_last) continue;

                const uint32_t cur_b3 = fastdiv(b, &kparams->div_ne12);
                const uint32_t cur_b2 = b - cur_b3 * ne12;
                const dma_addr_t dst_batch_base = dst->data + (dma_addr_t) cur_b2 * nb2 + (dma_addr_t) cur_b3 * nb3;

                const uint32_t chunk_m_offset = m_first - cur_m_start;
                const uint32_t dst_m_offset   = m_first - b_m_start;
                const uint32_t batch_nrows    = m_last - m_first;

                for (uint32_t m0 = 0; m0 < batch_nrows; m0 += 32) {
                    const uint32_t m_cnt = MIN(32u, batch_nrows - m0);
                    for (uint32_t r = 0; r < m_cnt; ++r) {
                        const uint8_t * restrict act_col = (const uint8_t *) (act_data + (chunk_m_offset + m0 + r) * act_stride);
                        void * dst_ptr = vtcm_dst_ptr + (size_t) r * 16;
                        mmctx->vec_dot_1x1(ne00, dst_ptr, ss0, act_col, mmctx->flat_store_1x1);
                    }
                    const dma_addr_t dst_addr = dst_batch_base + (dma_addr_t) (dst_m_offset + m0) * dst_row_size + ir0_dst_off;
                    dma_queue_push(dma_q, dma_make_data(dst_addr, vtcm_dst_ptr), dst_row_size, 16, dst_elem_size, m_cnt);
                    dma_queue_pop(dma_q);
                }
            }
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ir0);
        }

        b_grp_start = b_grp_end;
    }
}

#define MMID_MATRIX_ROW(row_id, i1) matrix_rows[(row_id) * mmctx->mapping_stride + (i1)]

static void hvx_mm_id_tiled(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    htp_matmul_preamble;

    const uint32_t src0_start_row  = mmctx->src0_row_start + src0_nrows_per_hvx * ith;
    const uint32_t src0_end_row    = MIN(src0_start_row + src0_nrows_per_hvx, mmctx->src0_row_end);


    if (src0_start_row >= src0_end_row) {
        return;
    }

    struct htp_thread_trace * tr = th->trace;

    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_prefetch = kparams->n_prefetch;
    assert(n_prefetch >= 2 && n_prefetch <= HTP_MM_MAX_PREFETCH && (n_prefetch & (n_prefetch - 1)) == 0);
    (void) n_prefetch;

    const uint32_t n_as  = ne02;        // n_expert

    const uint32_t *                matrix_row_counts = mmctx->matrix_row_counts;
    const struct mmid_row_mapping * matrix_rows       = mmctx->matrix_rows;

    const uint32_t dst_elem_size = (dst->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);

    const size_t act_stride = mmctx->vtcm_act_stride;

    // Per-HVX VTCMs for all tensors
    uint8_t * restrict vtcm_src0_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_hvx * ith;
    uint8_t * restrict vtcm_dst_ptr  = mmctx->vtcm_dst  + mmctx->vtcm_dst_size_per_hvx  * ith;
    uint8_t * restrict act_data = mmctx->vtcm_act;

    // Pipelined flattened cross-expert path for MTP verify (M=2..8)
    const uint32_t n_ct_e  = (mmctx->src0_row_end - mmctx->src0_row_start + 31u) / 32u;
    const uint32_t ct_base = mmctx->src0_row_start / 32u;
    if (n_as <= 256u && n_ct_e > 0u) {
        uint16_t active_as[256];
        uint32_t n_active = 0, max_cne1 = 0;
        for (uint32_t a = 0; a < n_as; ++a) {
            const uint32_t c = matrix_row_counts[a];
            if (c > 0u) {
                active_as[n_active++] = (uint16_t) a;
                if (c > max_cne1) max_cne1 = c;
            }
        }
        if (n_active > 0u && max_cne1 <= 8u) {
            const uint32_t tile_size         = kparams->tile_size;
            const uint32_t aligned_tile_size = hvx_mm_vtcm_tile_stride(src0->type, tile_size, kparams->aligned_tile_size);
            const uint32_t n_k_tiles_w       = ne00 / htp_tensor_get_tile_k(src0->type);
            const uint32_t tile_row_stride   = n_k_tiles_w * tile_size;
            const uint32_t tile_row_aligned  = n_k_tiles_w * aligned_tile_size;
            const uint32_t slot_dst_bytes    = max_cne1 * 128u;
            const uint32_t n_dst_slots       = (uint32_t) (mmctx->vtcm_dst_size_per_hvx / slot_dst_bytes);
            const uint32_t max_desc_p        = 24u / (1u + max_cne1);
            const uint32_t eff_p             = MIN(MIN(n_prefetch, n_dst_slots), max_desc_p);
            if (eff_p >= 2u) {
                const uint32_t total_tiles = n_active * n_ct_e;
                const uint32_t base_per    = total_tiles / nth;
                const uint32_t rem         = total_tiles % nth;
                const uint32_t t_start     = ith * base_per + MIN(ith, rem);
                const uint32_t t_end       = t_start + base_per + (ith < rem ? 1u : 0u);
                if (t_start >= t_end) return;

                uint8_t  q_kind[64];
                uint32_t q_head = 0, q_tail = 0;
                uint32_t push_t = t_start;
                for (uint32_t d = 0; d < eff_p && push_t < t_end; d++, push_t++) {
                    const uint32_t pa  = active_as[push_t / n_ct_e];
                    const uint32_t pct = ct_base + (push_t % n_ct_e);
                    dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + (size_t) d * tile_row_aligned,
                                   src0->data + (dma_addr_t) pa * nb02 + (dma_addr_t) pct * tile_row_stride),
                                   hvx_mm_dma_dst_stride(src0->type, tile_size, aligned_tile_size), tile_size, tile_size, n_k_tiles_w);
                    q_kind[q_tail++ & 63u] = 0;
                }
                uint32_t wslot = 0, dslot = 0;
                for (uint32_t t = t_start; t < t_end; t++) {
                    while (q_head != q_tail && q_kind[q_head & 63u] == 1) { dma_queue_pop(dma_q); q_head++; }
                    const uint8_t * w_tile = (void *) dma_queue_pop(dma_q).dst;
                    q_head++;

                    const uint32_t cur_a = active_as[t / n_ct_e];
                    const uint32_t ct    = ct_base + (t % n_ct_e);
                    const uint32_t cne1  = matrix_row_counts[cur_a];
                    const float * exp_scale   = mmctx->vtcm_scale ? (mmctx->vtcm_scale + (size_t) cur_a * mmctx->scale_exp_stride) : NULL;
                    const float * w_scale_ptr = exp_scale ? (exp_scale + (size_t) ct * mmctx->scale_ct_stride) : NULL;
                    int valid_rows = (int) ne0 - (int) (ct * 32);
                    valid_rows = MIN(32, MAX(0, valid_rows));
                    const size_t ct_dst_off = (size_t) ct * 32 * dst_elem_size;
                    const size_t row_bytes  = (size_t) valid_rows * dst_elem_size;
                    uint8_t * dst_base_slot = vtcm_dst_ptr + (size_t) dslot * slot_dst_bytes;

                    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ct);
                    uint32_t r = 0;
                    for (; r + 1 < cne1; r += 2) {
                        struct mmid_row_mapping m0 = MMID_MATRIX_ROW(cur_a, r + 0);
                        struct mmid_row_mapping m1 = MMID_MATRIX_ROW(cur_a, r + 1);
                        const uint32_t ir0 = fastmodulo(m0.i1, ne11, &mmctx->mm_div_ne11);
                        const uint32_t ir1 = fastmodulo(m1.i1, ne11, &mmctx->mm_div_ne11);
                        mmctx->vec_dot_32x2(ne10, dst_base_slot + (size_t) r * 128u, dst_base_slot + (size_t) (r + 1) * 128u,
                                            w_tile, act_data + (ir0 + m0.i2 * ne11) * act_stride,
                                            act_data + (ir1 + m1.i2 * ne11) * act_stride,
                                            valid_rows, w_scale_ptr, w_scale_ptr, mmctx->store_row);
                    }
                    for (; r < cne1; ++r) {
                        struct mmid_row_mapping m0 = MMID_MATRIX_ROW(cur_a, r);
                        const uint32_t ir0 = fastmodulo(m0.i1, ne11, &mmctx->mm_div_ne11);
                        mmctx->vec_dot_32x1(ne10, dst_base_slot + (size_t) r * 128u,
                                            w_tile, act_data + (ir0 + m0.i2 * ne11) * act_stride,
                                            valid_rows, w_scale_ptr, mmctx->store_row);
                    }
                    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ct);

                    for (uint32_t wr = 0; wr < cne1; ++wr) {
                        struct mmid_row_mapping m0 = MMID_MATRIX_ROW(cur_a, wr);
                        const dma_addr_t dst_addr = dst->data + (dma_addr_t) m0.i1 * nb1 + (dma_addr_t) m0.i2 * nb2 + ct_dst_off;
                        dma_queue_push(dma_q, dma_make_data(dst_addr, dst_base_slot + (size_t) wr * 128u), row_bytes, row_bytes, row_bytes, 1);
                        q_kind[q_tail++ & 63u] = 1;
                    }
                    if (++dslot == eff_p) dslot = 0;

                    if (push_t < t_end) {
                        const uint32_t pa  = active_as[push_t / n_ct_e];
                        const uint32_t pct = ct_base + (push_t % n_ct_e);
                        dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + (size_t) wslot * tile_row_aligned,
                                       src0->data + (dma_addr_t) pa * nb02 + (dma_addr_t) pct * tile_row_stride),
                                       hvx_mm_dma_dst_stride(src0->type, tile_size, aligned_tile_size), tile_size, tile_size, n_k_tiles_w);
                        q_kind[q_tail++ & 63u] = 0;
                        push_t++;
                        if (++wslot == eff_p) wslot = 0;
                    }
                }
                while (q_head != q_tail) { dma_queue_pop(dma_q); q_head++; }
                return;
            }
        }
    }

    for (uint32_t cur_a = 0; cur_a < n_as; ++cur_a) {
        const int32_t cne1 = matrix_row_counts[cur_a];
        if (cne1 == 0) {
            continue;
        }

        const dma_addr_t src0_row = src0->data + (dma_addr_t) cur_a * nb02;
        const float * exp_scale = mmctx->vtcm_scale ? (mmctx->vtcm_scale + (size_t) cur_a * mmctx->scale_exp_stride) : NULL;

        const uint32_t tile_size = kparams->tile_size;
        const uint32_t aligned_tile_size = hvx_mm_vtcm_tile_stride(src0->type, tile_size, kparams->aligned_tile_size);
        const uint32_t n_k_tiles_w = ne00 / htp_tensor_get_tile_k(src0->type);
        const uint32_t tile_row_stride = n_k_tiles_w * tile_size;

        const uint32_t ct_start = src0_start_row / 32;
        const uint32_t ct_end   = (src0_end_row + 31) / 32;

        dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr, src0_row + (dma_addr_t) ct_start * tile_row_stride),
                       hvx_mm_dma_dst_stride(src0->type, tile_size, aligned_tile_size), tile_size, tile_size, n_k_tiles_w);

        for (uint32_t ct = ct_start; ct < ct_end; ct++) {
            const uint8_t * w_tile = (void *) dma_queue_pop(dma_q).dst;
            const float * w_scale_ptr = exp_scale ? (exp_scale + (size_t) ct * mmctx->scale_ct_stride) : NULL;

            int valid_rows = (int)ne0 - (int)(ct * 32);
            valid_rows = MIN(32, MAX(0, valid_rows));
            const size_t ct_dst_off = (size_t) ct * 32 * dst_elem_size;
            const size_t row_bytes  = (size_t) valid_rows * dst_elem_size;

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ct);
            for (uint32_t cid0 = 0; cid0 < (uint32_t) cne1; cid0 += 32) {
                const uint32_t cnt = MIN(32u, (uint32_t) cne1 - cid0);
                for (uint32_t r = 0; r < cnt; ++r) {
                    struct mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, cid0 + r);
                    const int               rm1         = row_mapping.i1;
                    const int               rm2         = row_mapping.i2;
                    const uint32_t          ir1         = fastmodulo(rm1, ne11, &mmctx->mm_div_ne11);
                    const uint8_t * restrict act_col    = (const uint8_t *) (act_data + (ir1 + rm2 * ne11) * act_stride);
                    mmctx->vec_dot_32x1(ne10, vtcm_dst_ptr + (size_t) r * 128, w_tile, act_col, valid_rows, w_scale_ptr, mmctx->store_row);
                }
                for (uint32_t r = 0; r < cnt; ++r) {
                    struct mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, cid0 + r);
                    const dma_addr_t dst_addr = dst->data + (dma_addr_t) row_mapping.i1 * nb1 + (dma_addr_t) row_mapping.i2 * nb2 + ct_dst_off;
                    dma_queue_push(dma_q, dma_make_data(dst_addr, vtcm_dst_ptr + (size_t) r * 128), row_bytes, row_bytes, row_bytes, 1);
                }
                dma_queue_flush(dma_q);
            }
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ct);

            if (ct + 1 < ct_end) {
                dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr, src0_row + (dma_addr_t) (ct + 1) * tile_row_stride),
                               hvx_mm_dma_dst_stride(src0->type, tile_size, aligned_tile_size), tile_size, tile_size, n_k_tiles_w);
            }
        }
    }
}

static void hvx_mv_id_tiled(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    htp_matmul_preamble;

    const struct htp_tensor * restrict ids = octx->src[2];
    struct htp_thread_trace * tr = th->trace;

    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_prefetch = kparams->n_prefetch;
    assert(n_prefetch >= 2 && n_prefetch <= HTP_MM_MAX_PREFETCH && (n_prefetch & (n_prefetch - 1)) == 0);
    assert(ne13 % ne03 == 0);

    const uint32_t dst_elem_size = (dst->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);
    const uint32_t n_aids = ids->ne[0];
    const uint32_t n_ids  = ne02;
    (void) n_ids;

    // Flatten (ie1, ct) across all active experts for balanced 6-thread load & continuous cross-expert DMA prefetch!
    const uint32_t ct0_all = mmctx->src0_row_start / 32;
    const uint32_t ct1_all = (mmctx->src0_row_end + 31) / 32;
    const uint32_t n_ct_e  = (ct1_all > ct0_all) ? (ct1_all - ct0_all) : 0;
    if (n_ct_e == 0 || n_aids == 0) return;

    uint32_t active_ie1[32];
    int32_t  active_eid[32];
    uint32_t n_act = 0;
    for (uint32_t ie1 = 0; ie1 < n_aids && n_act < 32; ++ie1) {
        const int32_t eid = mmctx->ids_data[ie1];
        if (eid >= 0) {
            assert(eid < (int32_t) n_ids);
            active_ie1[n_act] = ie1;
            active_eid[n_act] = eid;
            n_act++;
        }
    }
    const uint32_t total_tiles = n_act * n_ct_e;
    if (total_tiles == 0) return;

    const uint32_t t_base  = total_tiles / nth;
    const uint32_t t_rem   = total_tiles % nth;
    const uint32_t t_start = ith * t_base + MIN(ith, t_rem);
    const uint32_t t_end   = t_start + t_base + (ith < t_rem ? 1u : 0u);
    if (t_start >= t_end) return;

    uint8_t * restrict vtcm_src0_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_hvx * ith;
    uint8_t * restrict vtcm_dst_ptr  = mmctx->vtcm_dst  + mmctx->vtcm_dst_size_per_hvx  * ith;
    const uint8_t * restrict act_col = (const uint8_t *) mmctx->vtcm_act;

    const uint32_t tile_size = kparams->tile_size;
    const uint32_t aligned_tile_size = hvx_mm_vtcm_tile_stride(src0->type, tile_size, kparams->aligned_tile_size);
    const uint32_t n_k_tiles_w = ne00 / htp_tensor_get_tile_k(src0->type);
    const uint32_t tile_row_stride = n_k_tiles_w * tile_size;
    const uint32_t tile_row_transfer_size_aligned = n_k_tiles_w * aligned_tile_size;

    // Ring tracking read vs async write descriptors on dma_q (max in-flight = n_prefetch reads + 2 writes)
    const uint32_t dst_slot_stride = 128u;
    const uint32_t n_dst_slots = MIN(16u, MAX(1u, (uint32_t) (mmctx->vtcm_dst_size_per_hvx / dst_slot_stride)));
    const uint32_t eff_prefetch = MIN(n_prefetch, n_dst_slots);
    uint8_t  q_kind[64];
    uint32_t q_head = 0, q_tail = 0;

    uint32_t push_t = t_start;
    for (uint32_t d = 0; d < eff_prefetch && push_t < t_end; ++d, ++push_t) {
        const uint32_t ai = push_t / n_ct_e;
        const uint32_t ct = ct0_all + (push_t - ai * n_ct_e);
        const dma_addr_t src_addr = src0->data + (dma_addr_t) active_eid[ai] * nb02 + (dma_addr_t) ct * tile_row_stride;
        dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + d * tile_row_transfer_size_aligned, src_addr),
                       hvx_mm_dma_dst_stride(src0->type, tile_size, aligned_tile_size), tile_size, tile_size, n_k_tiles_w);
        q_kind[q_tail++ & 63u] = 0u;
    }

    uint32_t dslot = 0;
    for (uint32_t t = t_start; t < t_end; ++t) {
        // Pop any finished async writebacks ahead of the next weight read (guarantees dslot is free!)
        while (q_head < q_tail && q_kind[q_head & 63u] == 1u) {
            dma_queue_pop(dma_q);
            q_head++;
        }
        const uint8_t * w_tile = (void *) dma_queue_pop(dma_q).dst;
        q_head++;

        const uint32_t ai  = t / n_ct_e;
        const uint32_t ct  = ct0_all + (t - ai * n_ct_e);
        const int32_t  eid = active_eid[ai];
        const uint32_t ie1 = active_ie1[ai];
        const float *  exp_scale   = mmctx->vtcm_scale ? (mmctx->vtcm_scale + (size_t) eid * mmctx->scale_exp_stride) : NULL;
        const float *  w_scale_ptr = exp_scale ? (exp_scale + (size_t) ct * mmctx->scale_ct_stride) : NULL;

        int valid_rows = (int) ne0 - (int) (ct * 32);
        valid_rows = MIN(32, MAX(0, valid_rows));

        uint8_t * slot_ptr = vtcm_dst_ptr + (size_t) dslot * dst_slot_stride;
        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ct);
        mmctx->vec_dot_32x1(ne10, slot_ptr, w_tile, act_col, valid_rows, w_scale_ptr, mmctx->store_row);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ct);

        // Push async writeback BEFORE next read so it is ALWAYS popped before dslot wraps around!
        const dma_addr_t dst_addr = dst->data + (dma_addr_t) ie1 * nb1 + (size_t) (ct * 32) * dst_elem_size;
        const size_t wbytes = (size_t) valid_rows * dst_elem_size;
        dma_queue_push(dma_q, dma_make_data(dst_addr, slot_ptr), wbytes, wbytes, wbytes, 1);
        q_kind[q_tail++ & 63u] = 1u;
        if (++dslot >= eff_prefetch) dslot = 0;

        if (push_t < t_end) {
            const uint32_t pai = push_t / n_ct_e;
            const uint32_t pct = ct0_all + (push_t - pai * n_ct_e);
            const dma_addr_t src_addr = src0->data + (dma_addr_t) active_eid[pai] * nb02 + (dma_addr_t) pct * tile_row_stride;
            dma_queue_push(dma_q, dma_make_data(w_tile, src_addr),
                           hvx_mm_dma_dst_stride(src0->type, tile_size, aligned_tile_size), tile_size, tile_size, n_k_tiles_w);
            q_kind[q_tail++ & 63u] = 0u;
            push_t++;
        }
    }
    while (q_head < q_tail) {
        dma_queue_pop(dma_q);
        q_head++;
    }
}

static void hvx_mv_id_nx_tiled(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct htp_mm_context * mmctx = (struct htp_mm_context *) data;
    struct htp_ops_context * octx = mmctx->octx;
    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_weights      = kparams->n_weights;
    const struct htp_tensor * restrict src0 = octx->src[0];
    const struct htp_tensor * restrict act  = octx->src[n_weights];
    const struct htp_tensor * restrict ids  = octx->src[n_weights + 1];
    dma_queue * dma_q = th->dma_q;
    struct htp_thread_trace * tr = th->trace;

    const uint32_t n_prefetch = kparams->n_prefetch;
    assert(n_prefetch >= 2 && n_prefetch <= HTP_MM_MAX_PREFETCH && (n_prefetch & (n_prefetch - 1)) == 0);

    const uint32_t n_aids = ids->ne[0];
    const uint32_t n_ids  = src0->ne[2];
    (void) n_ids;

    // Precompute active experts and per-weight tile ranges (eliminates Thread-5 67% starvation & 640 DDR drains!)
    uint32_t active_ie1[32];
    int32_t  active_eid[32];
    uint32_t n_act = 0;
    for (uint32_t ie1 = 0; ie1 < n_aids && n_act < 32; ++ie1) {
        const int32_t eid = mmctx->ids_data[ie1];
        if (eid >= 0) {
            assert(eid < (int32_t) n_ids);
            active_ie1[n_act] = ie1;
            active_eid[n_act] = eid;
            n_act++;
        }
    }
    if (n_act == 0) return;

    struct {
        const struct htp_tensor * src_w;
        const struct htp_tensor * dst;
        uint32_t dst_elem_size;
        uint32_t ct0;
        uint32_t n_ct;
        uint32_t n_k_tiles_w;
        uint32_t tile_row_stride;
        uint32_t tile_row_transfer_size_aligned;
        uint32_t w_scale_ct_stride;
        hvx_tiled_store_row_fn_t store_row;
    } wp_info[8];

    const uint32_t tile_size = kparams->tile_size;
    const uint32_t aligned_tile_size = hvx_mm_vtcm_tile_stride(src0->type, tile_size, kparams->aligned_tile_size);
    uint32_t tiles_per_exp = 0;
    uint32_t n_valid_w = 0;
    for (uint32_t p = 0; p < n_weights && p < 8; ++p) {
        const struct htp_tensor * src_w = octx->src[p];
        const struct htp_tensor * dst   = octx->dsts[p];
        if (!src_w || !dst) continue;
        uint32_t start_row = 0, end_row = src_w->ne[1];
        if (octx->ctx->mdev.count > 1) {
            const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(src_w->ne[1], 32, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
            start_row = range.start;
            end_row   = range.start + range.count;
        }
        const uint32_t ct0 = start_row / 32;
        const uint32_t ct1 = (end_row + 31) / 32;
        if (ct1 <= ct0) continue;
        const uint32_t des = (dst->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);
        const uint32_t nkw = src_w->ne[0] / htp_tensor_get_tile_k(src_w->type);
        wp_info[n_valid_w].src_w = src_w;
        wp_info[n_valid_w].dst   = dst;
        wp_info[n_valid_w].dst_elem_size = des;
        wp_info[n_valid_w].ct0   = ct0;
        wp_info[n_valid_w].n_ct  = ct1 - ct0;
        wp_info[n_valid_w].n_k_tiles_w = nkw;
        wp_info[n_valid_w].tile_row_stride = nkw * tile_size;
        wp_info[n_valid_w].tile_row_transfer_size_aligned = nkw * aligned_tile_size;
        wp_info[n_valid_w].w_scale_ct_stride = mmctx->scales_ct_stride[p];
        wp_info[n_valid_w].store_row = mmctx->vtcm_scales[p]
            ? resolve_hvx_tiled_store_row_scaled_fn(des, mmctx->scales_scalar_exp[p] != 0)
            : resolve_hvx_tiled_store_row_fn(des, false, sizeof(float));
        tiles_per_exp += (ct1 - ct0);
        n_valid_w++;
    }
    const uint32_t total_tiles = n_act * tiles_per_exp;
    if (total_tiles == 0) return;

    const uint32_t t_base  = total_tiles / nth;
    const uint32_t t_rem   = total_tiles % nth;
    const uint32_t t_start = ith * t_base + MIN(ith, t_rem);
    const uint32_t t_end   = t_start + t_base + (ith < t_rem ? 1u : 0u);
    if (t_start >= t_end) return;

    uint8_t * restrict vtcm_src0_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_hvx * ith;
    uint8_t * restrict vtcm_dst_ptr  = mmctx->vtcm_dst  + mmctx->vtcm_dst_size_per_hvx  * ith;
    const uint8_t * restrict act_col = (const uint8_t *) mmctx->vtcm_act;

    const uint32_t dst_slot_stride = 128u;
    const uint32_t n_dst_slots = MIN(16u, MAX(1u, (uint32_t) (mmctx->vtcm_dst_size_per_hvx / dst_slot_stride)));
    const uint32_t eff_prefetch = MIN(n_prefetch, n_dst_slots);
    uint8_t  q_kind[64];
    uint32_t q_head = 0, q_tail = 0;

    // Helper macro to decode flat tile index `idx` -> (ai, wi, ct)
    #define DECODE_FLAT_NX(idx, _ai, _wi, _ct) do { \
        _ai = (idx) / tiles_per_exp; \
        uint32_t _rem = (idx) - _ai * tiles_per_exp; \
        _wi = 0; \
        while (_rem >= wp_info[_wi].n_ct) { _rem -= wp_info[_wi].n_ct; _wi++; } \
        _ct = wp_info[_wi].ct0 + _rem; \
    } while (0)

    uint32_t push_t = t_start;
    for (uint32_t d = 0; d < eff_prefetch && push_t < t_end; ++d, ++push_t) {
        uint32_t pai, pwi, pct;
        DECODE_FLAT_NX(push_t, pai, pwi, pct);
        const dma_addr_t src_addr = wp_info[pwi].src_w->data
            + (dma_addr_t) active_eid[pai] * wp_info[pwi].src_w->nb[2]
            + (dma_addr_t) pct * wp_info[pwi].tile_row_stride;
        dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + d * wp_info[pwi].tile_row_transfer_size_aligned, src_addr),
                       hvx_mm_dma_dst_stride(src0->type, tile_size, aligned_tile_size), tile_size, tile_size, wp_info[pwi].n_k_tiles_w);
        q_kind[q_tail++ & 63u] = 0u;
    }

    uint32_t dslot = 0;
    for (uint32_t t = t_start; t < t_end; ++t) {
        while (q_head < q_tail && q_kind[q_head & 63u] == 1u) {
            dma_queue_pop(dma_q);
            q_head++;
        }
        const uint8_t * w_tile = (void *) dma_queue_pop(dma_q).dst;
        q_head++;

        uint32_t ai, wi, ct;
        DECODE_FLAT_NX(t, ai, wi, ct);
        const int32_t  eid = active_eid[ai];
        const uint32_t ie1 = active_ie1[ai];
        const struct htp_tensor * dst = wp_info[wi].dst;
        const float * exp_scale   = mmctx->vtcm_scales[wi] ? (mmctx->vtcm_scales[wi] + (size_t) eid * mmctx->scales_exp_stride[wi]) : NULL;
        const float * w_scale_ptr = exp_scale ? (exp_scale + (size_t) ct * wp_info[wi].w_scale_ct_stride) : NULL;

        int valid_rows = (int) dst->ne[0] - (int) (ct * 32);
        valid_rows = MIN(32, MAX(0, valid_rows));

        uint8_t * slot_ptr = vtcm_dst_ptr + (size_t) dslot * dst_slot_stride;
        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ct);
        mmctx->vec_dot_32x1(act->ne[0], slot_ptr, w_tile, act_col, valid_rows, w_scale_ptr, wp_info[wi].store_row);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ct);

        const dma_addr_t dst_addr = dst->data + (dma_addr_t) ie1 * dst->nb[1] + (size_t) (ct * 32) * wp_info[wi].dst_elem_size;
        const size_t wbytes = (size_t) valid_rows * wp_info[wi].dst_elem_size;
        dma_queue_push(dma_q, dma_make_data(dst_addr, slot_ptr), wbytes, wbytes, wbytes, 1);
        q_kind[q_tail++ & 63u] = 1u;
        if (++dslot >= eff_prefetch) dslot = 0;

        if (push_t < t_end) {
            uint32_t pai, pwi, pct;
            DECODE_FLAT_NX(push_t, pai, pwi, pct);
            const dma_addr_t src_addr = wp_info[pwi].src_w->data
                + (dma_addr_t) active_eid[pai] * wp_info[pwi].src_w->nb[2]
                + (dma_addr_t) pct * wp_info[pwi].tile_row_stride;
            dma_queue_push(dma_q, dma_make_data(w_tile, src_addr),
                           hvx_mm_dma_dst_stride(src0->type, tile_size, aligned_tile_size), tile_size, tile_size, wp_info[pwi].n_k_tiles_w);
            q_kind[q_tail++ & 63u] = 0u;
            push_t++;
        }
    }
    while (q_head < q_tail) {
        dma_queue_pop(dma_q);
        q_head++;
    }
    #undef DECODE_FLAT_NX
}

static void hvx_mm_id_nx_tiled(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct htp_mm_context * mmctx = (struct htp_mm_context *) data;
    struct htp_ops_context * octx = mmctx->octx;
    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_weights      = kparams->n_weights;
    const struct htp_tensor * restrict src0 = octx->src[0];
    const struct htp_tensor * restrict act  = octx->src[n_weights];


    struct htp_thread_trace * tr = th->trace;

    const uint32_t n_prefetch = kparams->n_prefetch;
    assert(n_prefetch >= 2 && n_prefetch <= HTP_MM_MAX_PREFETCH && (n_prefetch & (n_prefetch - 1)) == 0);
    (void) n_prefetch;

    const uint32_t n_as = src0->ne[2];

    const uint32_t * matrix_row_counts = mmctx->matrix_row_counts;
    const struct mmid_row_mapping * matrix_rows = mmctx->matrix_rows;

    const size_t act_stride = mmctx->vtcm_act_stride;

    uint8_t * restrict vtcm_src0_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_hvx * ith;
    uint8_t * restrict vtcm_dst_ptr  = mmctx->vtcm_dst  + mmctx->vtcm_dst_size_per_hvx  * ith;
    uint8_t * restrict act_data = mmctx->vtcm_act;

    // Pipelined flattened cross-expert/cross-weight path for MTP verify (M=2..8, uniform Qwen4 gate+up MoE)
    bool uniform_nx = (n_weights >= 1u && n_weights <= 4u && n_as <= 256u && octx->ctx->mdev.count <= 1);
    for (uint32_t pi = 0; uniform_nx && pi < n_weights; ++pi) {
        if (!octx->src[pi] || !octx->dsts[pi] ||
            octx->src[pi]->ne[0] != src0->ne[0] || octx->src[pi]->ne[1] != src0->ne[1] ||
            octx->src[pi]->type  != src0->type) {
            uniform_nx = false;
        }
    }
    if (uniform_nx) {
        uint16_t active_as[256];
        uint32_t n_active = 0, max_cne1 = 0;
        for (uint32_t a = 0; a < n_as; ++a) {
            const uint32_t c = matrix_row_counts[a];
            if (c > 0u) {
                active_as[n_active++] = (uint16_t) a;
                if (c > max_cne1) max_cne1 = c;
            }
        }
        const uint32_t n_ct_w0 = (src0->ne[1] + 31u) / 32u;
        if (n_active > 0u && max_cne1 <= 8u && n_ct_w0 > 0u) {
            const uint32_t tile_size         = kparams->tile_size;
            const uint32_t aligned_tile_size = hvx_mm_vtcm_tile_stride(src0->type, tile_size, kparams->aligned_tile_size);
            const uint32_t n_k_tiles_w       = src0->ne[0] / htp_tensor_get_tile_k(src0->type);
            const uint32_t tile_row_stride   = n_k_tiles_w * tile_size;
            const uint32_t tile_row_aligned  = n_k_tiles_w * aligned_tile_size;
            const uint32_t slot_dst_bytes    = max_cne1 * 128u;
            const uint32_t n_dst_slots       = (uint32_t) (mmctx->vtcm_dst_size_per_hvx / slot_dst_bytes);
            const uint32_t max_desc_p        = 24u / (1u + max_cne1);
            const uint32_t eff_p             = MIN(MIN(n_prefetch, n_dst_slots), max_desc_p);
            if (eff_p >= 2u) {
                dma_queue * dma_q = th->dma_q;
                const uint32_t per_exp     = n_weights * n_ct_w0;
                const uint32_t total_tiles = n_active * per_exp;
                const uint32_t base_per    = total_tiles / nth;
                const uint32_t rem         = total_tiles % nth;
                const uint32_t t_start     = ith * base_per + MIN(ith, rem);
                const uint32_t t_end       = t_start + base_per + (ith < rem ? 1u : 0u);
                if (t_start >= t_end) return;

                uint8_t  q_kind[64];
                uint32_t q_head = 0, q_tail = 0;
                uint32_t push_t = t_start;
                for (uint32_t d = 0; d < eff_p && push_t < t_end; d++, push_t++) {
                    const uint32_t pa   = active_as[push_t / per_exp];
                    const uint32_t prem = push_t % per_exp;
                    const uint32_t pi   = prem / n_ct_w0;
                    const uint32_t pct  = prem % n_ct_w0;
                    const struct htp_tensor * sw = octx->src[pi];
                    dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + (size_t) d * tile_row_aligned,
                                   sw->data + (dma_addr_t) pa * sw->nb[2] + (dma_addr_t) pct * tile_row_stride),
                                   hvx_mm_dma_dst_stride(src0->type, tile_size, aligned_tile_size), tile_size, tile_size, n_k_tiles_w);
                    q_kind[q_tail++ & 63u] = 0;
                }
                uint32_t wslot = 0, dslot = 0;
                for (uint32_t t = t_start; t < t_end; t++) {
                    while (q_head != q_tail && q_kind[q_head & 63u] == 1) { dma_queue_pop(dma_q); q_head++; }
                    const uint8_t * w_tile = (void *) dma_queue_pop(dma_q).dst;
                    q_head++;

                    const uint32_t cur_a = active_as[t / per_exp];
                    const uint32_t rem_e = t % per_exp;
                    const uint32_t pi    = rem_e / n_ct_w0;
                    const uint32_t ct    = rem_e % n_ct_w0;
                    const uint32_t cne1  = matrix_row_counts[cur_a];
                    const struct htp_tensor * dst = octx->dsts[pi];
                    const uint32_t dst_elem_size  = (dst->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);
                    const float * exp_scale = mmctx->vtcm_scales[pi] ? (mmctx->vtcm_scales[pi] + (size_t) cur_a * mmctx->scales_exp_stride[pi]) : NULL;
                    const float * w_scale_ptr = exp_scale ? (exp_scale + (size_t) ct * mmctx->scales_ct_stride[pi]) : NULL;
                    const hvx_tiled_store_row_fn_t store_row = exp_scale
                        ? resolve_hvx_tiled_store_row_scaled_fn(dst_elem_size, mmctx->scales_scalar_exp[pi] != 0)
                        : resolve_hvx_tiled_store_row_fn(dst_elem_size, false, sizeof(float));

                    int valid_rows = (int) dst->ne[0] - (int) (ct * 32);
                    valid_rows = MIN(32, MAX(0, valid_rows));
                    const size_t ct_dst_off = (size_t) ct * 32 * dst_elem_size;
                    const size_t row_bytes  = (size_t) valid_rows * dst_elem_size;
                    uint8_t * dst_base_slot = vtcm_dst_ptr + (size_t) dslot * slot_dst_bytes;

                    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ct);
                    uint32_t r = 0;
                    for (; r + 1 < cne1; r += 2) {
                        struct mmid_row_mapping m0 = MMID_MATRIX_ROW(cur_a, r + 0);
                        struct mmid_row_mapping m1 = MMID_MATRIX_ROW(cur_a, r + 1);
                        const uint32_t ir0 = fastmodulo(m0.i1, act->ne[1], &mmctx->mm_div_ne11);
                        const uint32_t ir1 = fastmodulo(m1.i1, act->ne[1], &mmctx->mm_div_ne11);
                        mmctx->vec_dot_32x2(act->ne[0], dst_base_slot + (size_t) r * 128u, dst_base_slot + (size_t) (r + 1) * 128u,
                                            w_tile, act_data + (ir0 + m0.i2 * act->ne[1]) * act_stride,
                                            act_data + (ir1 + m1.i2 * act->ne[1]) * act_stride,
                                            valid_rows, w_scale_ptr, w_scale_ptr, store_row);
                    }
                    for (; r < cne1; ++r) {
                        struct mmid_row_mapping m0 = MMID_MATRIX_ROW(cur_a, r);
                        const uint32_t ir0 = fastmodulo(m0.i1, act->ne[1], &mmctx->mm_div_ne11);
                        mmctx->vec_dot_32x1(act->ne[0], dst_base_slot + (size_t) r * 128u,
                                            w_tile, act_data + (ir0 + m0.i2 * act->ne[1]) * act_stride,
                                            valid_rows, w_scale_ptr, store_row);
                    }
                    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ct);

                    for (uint32_t wr = 0; wr < cne1; ++wr) {
                        struct mmid_row_mapping m0 = MMID_MATRIX_ROW(cur_a, wr);
                        const dma_addr_t dst_addr = dst->data + (dma_addr_t) m0.i1 * dst->nb[1] + (dma_addr_t) m0.i2 * dst->nb[2] + ct_dst_off;
                        dma_queue_push(dma_q, dma_make_data(dst_addr, dst_base_slot + (size_t) wr * 128u), row_bytes, row_bytes, row_bytes, 1);
                        q_kind[q_tail++ & 63u] = 1;
                    }
                    if (++dslot == eff_p) dslot = 0;

                    if (push_t < t_end) {
                        const uint32_t pa   = active_as[push_t / per_exp];
                        const uint32_t prem = push_t % per_exp;
                        const uint32_t ppi  = prem / n_ct_w0;
                        const uint32_t pct  = prem % n_ct_w0;
                        const struct htp_tensor * psw = octx->src[ppi];
                        dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + (size_t) wslot * tile_row_aligned,
                                       psw->data + (dma_addr_t) pa * psw->nb[2] + (dma_addr_t) pct * tile_row_stride),
                                       hvx_mm_dma_dst_stride(src0->type, tile_size, aligned_tile_size), tile_size, tile_size, n_k_tiles_w);
                        q_kind[q_tail++ & 63u] = 0;
                        push_t++;
                        if (++wslot == eff_p) wslot = 0;
                    }
                }
                while (q_head != q_tail) { dma_queue_pop(dma_q); q_head++; }
                return;
            }
        }
    }

    for (uint32_t cur_a = 0; cur_a < n_as; ++cur_a) {
        const int32_t cne1 = matrix_row_counts[cur_a];
        if (cne1 == 0) continue;

        for (uint32_t p = 0; p < n_weights; ++p) {
            const struct htp_tensor * restrict src_w = octx->src[p];
            const struct htp_tensor * restrict dst   = octx->dsts[p];
            if (!src_w || !dst) continue;
            dma_queue * dma_q = th->dma_q;

            const uint32_t dst_elem_size = (dst->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);
            const float * exp_scale = mmctx->vtcm_scales[p] ? (mmctx->vtcm_scales[p] + (size_t) cur_a * mmctx->scales_exp_stride[p]) : NULL;
            const uint32_t w_scale_ct_stride = mmctx->scales_ct_stride[p];
            const hvx_tiled_store_row_fn_t store_row = exp_scale
                ? resolve_hvx_tiled_store_row_scaled_fn(dst_elem_size, mmctx->scales_scalar_exp[p] != 0)
                : resolve_hvx_tiled_store_row_fn(dst_elem_size, false, sizeof(float));
            const uint32_t ne01 = src_w->ne[1];
            uint32_t start_row = 0;
            uint32_t end_row   = ne01;
            if (octx->ctx->mdev.count > 1) {
                const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(ne01, 32, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
                start_row = range.start;
                end_row   = range.start + range.count;
            }

            const uint32_t nrows = end_row - start_row;
            uint32_t src0_nrows_per_hvx = fastdiv(nrows + nth - 1, &octx->n_hvx_div);
            src0_nrows_per_hvx = hex_round_up(src0_nrows_per_hvx, 32);

            const uint32_t src0_start_row = start_row + src0_nrows_per_hvx * ith;
            const uint32_t src0_end_row   = MIN(src0_start_row + src0_nrows_per_hvx, end_row);
            if (src0_start_row >= src0_end_row) continue;

            const dma_addr_t src0_row = src_w->data + (dma_addr_t) cur_a * src_w->nb[2];

            const uint32_t tile_size = kparams->tile_size;
            const uint32_t aligned_tile_size = hvx_mm_vtcm_tile_stride(src0->type, tile_size, kparams->aligned_tile_size);
            const uint32_t n_k_tiles_w = src_w->ne[0] / htp_tensor_get_tile_k(src_w->type);
            const uint32_t tile_row_stride = n_k_tiles_w * tile_size;

            const uint32_t ct_start = src0_start_row / 32;
            const uint32_t ct_end   = (src0_end_row + 31) / 32;

            dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr, src0_row + (dma_addr_t) ct_start * tile_row_stride),
                           hvx_mm_dma_dst_stride(src0->type, tile_size, aligned_tile_size), tile_size, tile_size, n_k_tiles_w);

            for (uint32_t ct = ct_start; ct < ct_end; ct++) {
                const uint8_t * w_tile = (void *) dma_queue_pop(dma_q).dst;
                const float * w_scale_ptr = exp_scale ? (exp_scale + (size_t) ct * w_scale_ct_stride) : NULL;

                int valid_rows = (int)dst->ne[0] - (int)(ct * 32);
                valid_rows = MIN(32, MAX(0, valid_rows));
                const size_t ct_dst_off = (size_t) ct * 32 * dst_elem_size;
                const size_t row_bytes  = (size_t) valid_rows * dst_elem_size;

                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ct);
                for (uint32_t cid0 = 0; cid0 < (uint32_t) cne1; cid0 += 32) {
                    const uint32_t cnt = MIN(32u, (uint32_t) cne1 - cid0);
                    for (uint32_t r = 0; r < cnt; ++r) {
                        struct mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, cid0 + r);
                        const int rm1 = row_mapping.i1;
                        const int rm2 = row_mapping.i2;
                        const uint32_t ir1 = fastmodulo(rm1, act->ne[1], &mmctx->mm_div_ne11);
                        const uint8_t * restrict act_col = (const uint8_t *) (act_data + (ir1 + rm2 * act->ne[1]) * act_stride);
                        mmctx->vec_dot_32x1(act->ne[0], vtcm_dst_ptr + (size_t) r * 128, w_tile, act_col, valid_rows, w_scale_ptr, store_row);
                    }
                    for (uint32_t r = 0; r < cnt; ++r) {
                        struct mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, cid0 + r);
                        const dma_addr_t dst_addr = dst->data + (dma_addr_t) row_mapping.i1 * dst->nb[1] + (dma_addr_t) row_mapping.i2 * dst->nb[2] + ct_dst_off;
                        dma_queue_push(dma_q, dma_make_data(dst_addr, vtcm_dst_ptr + (size_t) r * 128), row_bytes, row_bytes, row_bytes, 1);
                    }
                    dma_queue_flush(dma_q);
                }
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ct);

                if (ct + 1 < ct_end) {
                    dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr, src0_row + (dma_addr_t) (ct + 1) * tile_row_stride),
                                   hvx_mm_dma_dst_stride(src0->type, tile_size, aligned_tile_size), tile_size, tile_size, n_k_tiles_w);
                }
            }
        }
    }
}

static int hvx_mm_init_tiled_vec_dot(struct htp_mm_context * mmctx, enum htp_data_type type) {
    switch (type) {
        case HTP_TYPE_Q4_0:
            mmctx->type         = "q4_0_tiled-f32";
            mmctx->vec_dot_32x1 = tiled_vec_dot_q4_0_32x1;
            mmctx->vec_dot_32x2 = tiled_vec_dot_q4_0_32x2;
            return 0;
        case HTP_TYPE_Q4_1:
        case HTP_TYPE_Q4_K:
            mmctx->type         = "q4_1_tiled-f32";
            mmctx->vec_dot_32x1 = tiled_vec_dot_q4_1_32x1;
            mmctx->vec_dot_32x2 = tiled_vec_dot_q4_1_32x2;
            return 0;
        case HTP_TYPE_Q8_0:
            mmctx->type         = "q8_0_tiled-f32";
            mmctx->vec_dot_32x1 = tiled_vec_dot_q8_0_32x1;
            mmctx->vec_dot_32x2 = tiled_vec_dot_q8_0_32x2;
            return 0;
        case HTP_TYPE_Q5_0:
            mmctx->type         = "q5_0_tiled-f32";
            mmctx->vec_dot_32x1 = tiled_vec_dot_q5_0_32x1;
            mmctx->vec_dot_32x2 = tiled_vec_dot_q5_0_32x2;
            return 0;
        case HTP_TYPE_Q5_1:
        case HTP_TYPE_Q5_K:
            mmctx->type         = "q5_k_tiled-f32";
            mmctx->vec_dot_32x1 = tiled_vec_dot_q5_k_32x1;
            mmctx->vec_dot_32x2 = tiled_vec_dot_q5_k_32x2;
            return 0;
        case HTP_TYPE_Q6_K:
            mmctx->type         = "q6_k_tiled-f32";
            mmctx->vec_dot_32x1 = tiled_vec_dot_q6_k_32x1;
            mmctx->vec_dot_32x2 = tiled_vec_dot_q6_k_32x2;
            return 0;
        case HTP_TYPE_Q3_K:
            mmctx->type         = "q3_k_tiled-f32";
            mmctx->vec_dot_32x1 = tiled_vec_dot_q3_k_32x1;
            mmctx->vec_dot_32x2 = tiled_vec_dot_q3_k_32x2;
            return 0;
        case HTP_TYPE_Q2_K:
            mmctx->type         = "q2_k_tiled-f32";
            mmctx->vec_dot_32x1 = tiled_vec_dot_q2_k_32x1;
            mmctx->vec_dot_32x2 = tiled_vec_dot_q2_k_32x2;
            return 0;
        case HTP_TYPE_Q2_0:
            mmctx->type         = "q2_0_tiled-f32";
            mmctx->vec_dot_32x1 = tiled_vec_dot_q2_0_32x1;
            mmctx->vec_dot_32x2 = tiled_vec_dot_q2_0_32x2;
            return 0;
        case HTP_TYPE_IQ4_NL:
            mmctx->type         = "iq4nl_tiled-f32";
            mmctx->vec_dot_32x1 = tiled_vec_dot_iq4nl_32x1;
            mmctx->vec_dot_32x2 = tiled_vec_dot_iq4nl_32x2;
            return 0;
        case HTP_TYPE_IQ2_XXS:
            mmctx->type         = "iq2xxs_tiled-f32";
            mmctx->vec_dot_32x1 = tiled_vec_dot_iq2xxs_32x1;
            mmctx->vec_dot_32x2 = tiled_vec_dot_iq2xxs_32x2;
            return 0;
        case HTP_TYPE_IQ2_XS:
            mmctx->type         = "iq2xs_tiled-f32";
            mmctx->vec_dot_32x1 = tiled_vec_dot_iq2xs_32x1;
            mmctx->vec_dot_32x2 = tiled_vec_dot_iq2xs_32x2;
            return 0;
        case HTP_TYPE_IQ2_S:
            mmctx->type         = "iq2s_tiled-f32";
            mmctx->vec_dot_32x1 = tiled_vec_dot_iq2s_32x1;
            mmctx->vec_dot_32x2 = tiled_vec_dot_iq2s_32x2;
            return 0;
        case HTP_TYPE_IQ3_XXS:
            mmctx->type         = "iq3xxs_tiled-f32";
            mmctx->vec_dot_32x1 = tiled_vec_dot_iq3xxs_32x1;
            mmctx->vec_dot_32x2 = tiled_vec_dot_iq3xxs_32x2;
            return 0;
        case HTP_TYPE_IQ3_S:
            mmctx->type         = "iq3s_tiled-f32";
            mmctx->vec_dot_32x1 = tiled_vec_dot_iq3s_32x1;
            mmctx->vec_dot_32x2 = tiled_vec_dot_iq3s_32x2;
            return 0;
        case HTP_TYPE_MXFP4:
            mmctx->type         = "mxfp4_tiled-f32";
            mmctx->vec_dot_32x1 = tiled_vec_dot_mxfp4_32x1;
            mmctx->vec_dot_32x2 = tiled_vec_dot_mxfp4_32x2;
            return 0;
        case HTP_TYPE_NVFP4:
            mmctx->type         = "nvfp4_tiled-f32";
            mmctx->vec_dot_32x1 = tiled_vec_dot_nvfp4_32x1;
            mmctx->vec_dot_32x2 = tiled_vec_dot_nvfp4_32x2;
            return 0;
        case HTP_TYPE_F8_E4M3:
            mmctx->type         = "f8_e4m3_tiled-f16";
            mmctx->vec_dot_32x1 = tiled_vec_dot_f8_e4m3_32x1;
            mmctx->vec_dot_32x2 = tiled_vec_dot_f8_e4m3_32x2;
            return 0;
        case HTP_TYPE_Q1_0:
            mmctx->type         = "q1_0_tiled-f32";
            mmctx->vec_dot_32x1 = tiled_vec_dot_q1_0_32x1;
            mmctx->vec_dot_32x2 = tiled_vec_dot_q1_0_32x2;
            return 0;
        case HTP_TYPE_F16:
            mmctx->type         = "f16_tiled-f16";
            mmctx->vec_dot_32x1 = tiled_vec_dot_f16_32x1;
            mmctx->vec_dot_32x2 = tiled_vec_dot_f16_32x2;
            return 0;
        default:
            return -1;
    }
}

int hvx_mm_matmul(struct htp_ops_context * octx) {
    htp_matmul_tensors_preamble;

    struct htp_thread_trace * tr = &octx->ctx->trace[0];
    htp_trace_event_start(tr, HTP_TRACE_EVT_INIT, 0);

    struct htp_mm_context mmctx_struct = {0};
    struct htp_mm_context * mmctx = &mmctx_struct;
    mmctx->octx = octx;
    mmctx->act = act;

    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;

    const uint32_t src0_nrows = ne01;
    const uint32_t act_nrows  = ne11 * ne12 * ne13;
    mmctx->act_nrows = act_nrows;

    uint32_t src0_row_start = 0;
    uint32_t src0_row_end   = src0_nrows;

    const size_t act_elem_size  = (act->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);
    const size_t dst_elem_size  = (dst->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);
    const size_t bias_elem_size = (bias && bias->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);

    if (octx->ctx->mdev.count > 1) {
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(src0_nrows, 32, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
        src0_row_start = range.start;
        src0_row_end   = range.start + range.count;
    }

    if (src0_row_start >= src0_row_end) {
        return HTP_STATUS_OK;
    }

    const uint32_t nrows = src0_row_end - src0_row_start;
    mmctx->src0_row_start = src0_row_start;
    mmctx->src0_row_end   = src0_row_end;

    const bool is_tiled = htp_tensor_is_tiled(src0);

    const uint32_t eff_nhvx = (kparams->n_hvx > 0 && kparams->n_hvx < octx->n_hvx) ? kparams->n_hvx : octx->n_hvx;

    // Compute src0_nrows_per_hvx
    mmctx->src0_nrows_per_hvx = (eff_nhvx == octx->n_hvx)
                              ? fastdiv(nrows + octx->n_hvx - 1, &octx->n_hvx_div)
                              : ((nrows + eff_nhvx - 1) / eff_nhvx);
    if (is_tiled) {
        mmctx->src0_nrows_per_hvx = hex_round_up(mmctx->src0_nrows_per_hvx, 32);
    } else {
        mmctx->src0_nrows_per_hvx += (mmctx->src0_nrows_per_hvx & 1); // round up to even
    }

    const size_t src0_row_size = nb01;
    const size_t dst_row_size  = (size_t) ne0 * sizeof(float);
    const size_t act_row_size  = kparams->act_row_size;

    const size_t src0_row_size_padded = hex_round_up(src0_row_size, 128);

    work_queue_func_t quant_task_func;
    work_queue_func_t matmul_task_func;
    uint32_t n_quant_tasks = 1;
    const bool is_batched = (ne12 > 1 || ne13 > 1 || ne02 > 1 || ne03 > 1);
    if (is_batched) {
        matmul_task_func = is_tiled ? hvx_mm_4d_tiled : hvx_mm_4d_flat;
    } else if (act_nrows > 1) {
        matmul_task_func = is_tiled ? hvx_mm_2d_tiled : hvx_mm_2d_flat;
    } else {
        matmul_task_func = is_tiled ? hvx_mv_2d_tiled : hvx_mv_2d_flat;
    }

    const struct htp_tensor * scale = ((kparams->scale_mask & 1) != 0)
        ? ((octx->op == HTP_OP_MUL_MAT_ADD) ? octx->src[3] : octx->src[2])
        : NULL;
    const bool use_mv = !is_batched && act_nrows == 1;
    if (scale && !use_mv) {
        mmctx->store_row = resolve_hvx_tiled_store_row_scaled_fn(dst_elem_size, false);
    } else {
        mmctx->store_row = resolve_hvx_tiled_store_row_fn(dst_elem_size, bias != NULL && !is_batched, bias_elem_size);
    }
    mmctx->flat_store_1x1 = resolve_hvx_flat_store_1x1_fn(dst_elem_size);
    mmctx->flat_store_2x1 = resolve_hvx_flat_store_2x1_fn(dst_elem_size);

    bool need_quant = true;

    switch (kparams->kernel_type) {
        case HTP_MM_KERNEL_HVX_F16_F16_VTCM:
            quant_task_func        = (act->type == HTP_TYPE_F32) ? quantize_f32_f16 : quantize_f16_f16;
            need_quant             = (act->type == HTP_TYPE_F32);
            mmctx->type            = (act->type == HTP_TYPE_F32) ? "f32-f16" : "f16-f16";
            mmctx->vec_dot_1x1     = flat_vec_dot_f16_f16_aa_1x1;
            mmctx->vec_dot_2x1     = flat_vec_dot_f16_f16_aa_2x1;
            mmctx->vec_dot_2x2     = flat_vec_dot_f16_f16_aa_2x2;
            break;

        case HTP_MM_KERNEL_HVX_F32_F32_VTCM:
            quant_task_func        = (act->type == HTP_TYPE_F16) ? quantize_f16_f32 : NULL;
            need_quant             = (act->type == HTP_TYPE_F16);
            n_quant_tasks          = need_quant ? MIN(act_nrows, octx->n_hvx) : 1;
            mmctx->type            = "f32-f32";
            mmctx->vec_dot_1x1     = flat_vec_dot_f32_f32_aa_1x1;
            mmctx->vec_dot_2x1     = flat_vec_dot_f32_f32_aa_2x1;
            mmctx->vec_dot_2x2     = flat_vec_dot_f32_f32_aa_2x2;
            break;

        case HTP_MM_KERNEL_HVX_BF16_F32_VTCM:
            quant_task_func        = (act->type == HTP_TYPE_F16) ? quantize_f16_f32 : NULL;
            need_quant             = (act->type == HTP_TYPE_F16);
            n_quant_tasks          = need_quant ? MIN(act_nrows, octx->n_hvx) : 1;
            mmctx->type            = "bf16-f32";
            mmctx->vec_dot_1x1     = flat_vec_dot_bf16_f32_aa_1x1;
            mmctx->vec_dot_2x1     = flat_vec_dot_bf16_f32_aa_2x1;
            mmctx->vec_dot_2x2     = flat_vec_dot_bf16_f32_aa_2x2;
            break;

        case HTP_MM_KERNEL_HVX_QUANT_BLOCK:
        case HTP_MM_KERNEL_HVX_QUANT_ROW:
        default: {
            if (hvx_mm_init_tiled_vec_dot(mmctx, src0->type) != 0) {
                return HTP_STATUS_NO_SUPPORT;
            }

            const uint32_t qk = HTP_MM_ACT_BLOCK_K;
            const uint32_t nb = (ne10 + qk - 1) / qk;
            const uint32_t total_nb = act_nrows * nb;

            if (act_nrows < octx->n_hvx && !is_batched) {
                n_quant_tasks = MIN(total_nb, octx->n_hvx);
                quant_task_func = htp_mm_act_quant_block_func(src0->type, act->type);
                for (uint32_t ith = 0; ith < n_quant_tasks; ++ith) {
                    uint32_t ib_first = (total_nb * ith) / n_quant_tasks;
                    uint32_t ib_last  = (total_nb * (ith + 1)) / n_quant_tasks;
                    mmctx->quant_ib_first[ith] = ib_first;
                    mmctx->quant_ib_last[ith]  = ib_last;
                    mmctx->quant_r[ith]        = ib_first / nb;
                    mmctx->quant_c[ith]        = ib_first % nb;
                }
            } else {
                n_quant_tasks = MIN(act_nrows, octx->n_hvx);
                quant_task_func = htp_mm_act_quant_row_func(src0->type, act->type);
            }
            break;
        }
    }

    const uint32_t m_chunk = (kparams->m_chunk > 0 && (uint32_t) kparams->m_chunk < act_nrows)
                           ? (uint32_t) kparams->m_chunk : act_nrows;
    const uint32_t m_layout_rows = m_chunk;

    struct htp_mm_hvx_vtcm_layout L;
    htp_mm_hvx_vtcm_layout_build_ex(&L, kparams->kernel_type, src0->type, ne10, m_layout_rows, eff_nhvx,
                                    dst_row_size, src0_row_size, act_elem_size, bias ? bias->nb[1] : 0,
                                    (size_t) kparams->vtcm_scale_size, kparams->n_prefetch, false, false);

    mmctx->vtcm_act_size_per_hvx  = L.act_bytes;
    mmctx->vtcm_src0_size_per_hvx = (eff_nhvx == octx->n_hvx) ? fastdiv(L.src0_bytes, &octx->n_hvx_div) : (L.src0_bytes / eff_nhvx);
    mmctx->vtcm_dst_size_per_hvx  = (eff_nhvx == octx->n_hvx) ? fastdiv(L.dst_bytes, &octx->n_hvx_div) : (L.dst_bytes / eff_nhvx);

    const size_t vtcm_size = L.total_bytes;

    FARF(HIGH, "matmul-%s : src0-vtcm-size %zu act-vtcm-size %zu dst-vtcm-size %zu (%zu)\n", mmctx->type,
         L.src0_bytes, L.act_bytes, L.dst_bytes, vtcm_size);

    FARF(HIGH, "matmul-%s : %ux%ux%ux%u * %ux%ux%ux%u-> %ux%ux%ux%u (0x%p, 0x%p, 0x%p)\n", mmctx->type, src0->ne[0],
         src0->ne[1], src0->ne[2], src0->ne[3], act->ne[0], act->ne[1], act->ne[2], act->ne[3], dst->ne[0],
         dst->ne[1], dst->ne[2], dst->ne[3], src0->data, act->data, dst->data);

    if (octx->ctx->vtcm_size < vtcm_size) {
        FARF(ERROR, "matmul-%s : current VTCM reservation %zu is too small, needed %zu\n", mmctx->type,
             octx->ctx->vtcm_size, vtcm_size);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    uint8_t * const base = (uint8_t *) octx->ctx->vtcm_base;
    mmctx->vtcm_act      = VTCM_LAYOUT_PTR(uint8_t, base, L.off_act);
    mmctx->vtcm_src0     = VTCM_LAYOUT_PTR(uint8_t, base, L.off_src0);
    mmctx->vtcm_bias     = VTCM_LAYOUT_PTR(uint8_t, base, L.off_bias);
    mmctx->vtcm_scale    = VTCM_LAYOUT_PTR_OPTIONAL(float, base, L.off_scale, scale != NULL);
    mmctx->vtcm_dst      = VTCM_LAYOUT_PTR(uint8_t, base, L.off_dst);
    mmctx->vtcm_act_raw  = VTCM_LAYOUT_PTR(uint8_t, base, L.off_act_raw);
    hvx_mm_iq2xxs_lut_init(base, &L);

    if (scale) {
        const uint32_t smode = htp_mm_scale_mode_get(kparams->scale_mode, 0);
        const bool per_ch = htp_mm_scale_is_per_channel(smode);
        const size_t scale_bytes = per_ch ? ((size_t) ne01 * sizeof(float)) : sizeof(float);
        mmctx->scale_ct_stride = per_ch ? 32u : 0u;
        htp_mm_load_scale(octx->ctx->dma[0], mmctx->vtcm_scale, scale->data, scale_bytes, !per_ch);
    }

    mmctx->vtcm_src0_stride = src0_row_size_padded;
    mmctx->vtcm_act_stride  = act_row_size;
    if (kparams->kernel_type == HTP_MM_KERNEL_HVX_QUANT_BLOCK || kparams->kernel_type == HTP_MM_KERNEL_HVX_QUANT_ROW) {
        mmctx->vtcm_act_raw_stride = htp_mm_act_raw_row_size(ne10, act_elem_size);
    } else if (kparams->kernel_type == HTP_MM_KERNEL_HVX_F16_F16_VTCM ||
               ((kparams->kernel_type == HTP_MM_KERNEL_HVX_F32_F32_VTCM ||
                 kparams->kernel_type == HTP_MM_KERNEL_HVX_BF16_F32_VTCM) &&
                act_elem_size == sizeof(__fp16))) {
        mmctx->vtcm_act_raw_stride = hex_round_up(ne10 * act_elem_size, 128);
    } else {
        mmctx->vtcm_act_raw_stride = 0;
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);

    if (kparams->m_chunk > 0 && (uint32_t) kparams->m_chunk < act_nrows) {
        for (uint32_t m_start = 0; m_start < act_nrows; m_start += m_chunk) {
            const uint32_t cur_m_rows = MIN(act_nrows - m_start, m_chunk);
            mmctx->cur_m_start = m_start;
            mmctx->cur_m_rows  = cur_m_rows;

            if (need_quant) {
                hvx_mm_transfer_act(octx, kparams, act, mmctx->vtcm_act_raw, mmctx->vtcm_act_raw_stride, m_start, cur_m_rows);

                const uint32_t qk = HTP_MM_ACT_BLOCK_K;
                const uint32_t nb = (ne10 + qk - 1) / qk;
                const uint32_t total_nb = cur_m_rows * nb;
                uint32_t quant_tasks;
                work_queue_func_t q_func;
                if (cur_m_rows < octx->n_hvx && (kparams->kernel_type == HTP_MM_KERNEL_HVX_QUANT_BLOCK || kparams->kernel_type == HTP_MM_KERNEL_HVX_QUANT_ROW)) {
                    quant_tasks = MIN(total_nb, octx->n_hvx);
                    q_func = htp_mm_act_quant_block_func(src0->type, act->type);
                    for (uint32_t ith = 0; ith < quant_tasks; ++ith) {
                        uint32_t ib_first = (total_nb * ith) / quant_tasks;
                        uint32_t ib_last  = (total_nb * (ith + 1)) / quant_tasks;
                        mmctx->quant_ib_first[ith] = ib_first;
                        mmctx->quant_ib_last[ith]  = ib_last;
                        mmctx->quant_r[ith]        = ib_first / nb;
                        mmctx->quant_c[ith]        = ib_first % nb;
                    }
                } else {
                    quant_tasks = MIN(cur_m_rows, octx->n_hvx);
                    q_func = quant_task_func;
                    mmctx->n_quant_rows_per_hvx = (cur_m_rows + quant_tasks - 1) / quant_tasks;
                }
                mmctx->n_quant_tasks = quant_tasks;
                work_queue_run(octx->ctx->hvx_queue, q_func, mmctx, quant_tasks);
            } else {
                hvx_mm_transfer_act(octx, kparams, act, mmctx->vtcm_act, mmctx->vtcm_act_stride, m_start, cur_m_rows);
            }

            work_queue_run(octx->ctx->hvx_queue, matmul_task_func, mmctx, eff_nhvx);
        }
    } else {
        mmctx->cur_m_start = 0;
        mmctx->cur_m_rows  = act_nrows;

        if (need_quant) {
            hvx_mm_transfer_act(octx, kparams, act, mmctx->vtcm_act_raw, mmctx->vtcm_act_raw_stride, 0, act_nrows);
            mmctx->n_quant_rows_per_hvx = (act_nrows + n_quant_tasks - 1) / n_quant_tasks;
            mmctx->n_quant_tasks = n_quant_tasks;
            work_queue_run(octx->ctx->hvx_queue, quant_task_func, mmctx, n_quant_tasks);
        } else {
            hvx_mm_transfer_act(octx, kparams, act, mmctx->vtcm_act, mmctx->vtcm_act_stride, 0, act_nrows);
        }

        work_queue_run(octx->ctx->hvx_queue, matmul_task_func, mmctx, eff_nhvx);
    }

    return HTP_STATUS_OK;
}

static int hvx_mm_matmul_id_impl(
    struct htp_ops_context * octx,
    struct htp_mm_context * mmctx,
    work_queue_func_t hvx_mmid_task_func
) {
    htp_matmul_tensors_preamble;
    const struct htp_tensor * restrict __attribute__((unused)) ids = octx->src[2];
    const uint32_t src0_row_size_padded = mmctx->src0_row_size_padded;
    const uint32_t act_nrows            = mmctx->act_nrows;

    struct htp_thread_trace * tr = &octx->ctx->trace[0];
    htp_trace_event_start(tr, HTP_TRACE_EVT_INIT, 0);

    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const size_t src0_row_size = nb01;

    const uint32_t qk = HTP_MM_ACT_BLOCK_K;
    const uint32_t nb = (ne10 + qk - 1) / qk;
    const uint32_t total_nb = act_nrows * nb;

    work_queue_func_t quant_task_func;
    uint32_t n_quant_tasks = 1;
    if (act_nrows < octx->n_hvx) {
        n_quant_tasks = MIN(total_nb, octx->n_hvx);
        quant_task_func = htp_mm_act_quant_block_func(src0->type, act->type);
        for (uint32_t ith = 0; ith < n_quant_tasks; ++ith) {
            uint32_t ib_first = (total_nb * ith) / n_quant_tasks;
            uint32_t ib_last  = (total_nb * (ith + 1)) / n_quant_tasks;
            mmctx->quant_ib_first[ith] = ib_first;
            mmctx->quant_ib_last[ith]  = ib_last;
            mmctx->quant_r[ith]        = ib_first / nb;
            mmctx->quant_c[ith]        = ib_first % nb;
        }
    } else {
        n_quant_tasks = MIN(act_nrows, octx->n_hvx);
        quant_task_func = htp_mm_act_quant_row_func(src0->type, act->type);
    }
    const size_t act_row_size  = kparams->act_row_size;
    size_t act_elem_size = (act->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);

    const size_t dst_row_size = (size_t) ne0 * sizeof(float);
    struct htp_mm_hvx_vtcm_layout L;
    htp_mm_hvx_vtcm_layout_build_ex(&L, kparams->kernel_type, src0->type, ne10, act_nrows, octx->n_hvx,
                                    dst_row_size, src0_row_size, act_elem_size, 0,
                                    (size_t) kparams->vtcm_scale_size, kparams->n_prefetch, true, false);

    const size_t vtcm_size = L.total_bytes;

    FARF(HIGH, "matmul-id-%s : src0-spad-size %zu act-spad-size %zu bias-spad-size 0 dst-spad-size %zu (%zu)\n", mmctx->type,
         L.src0_bytes, L.act_bytes, L.dst_bytes, vtcm_size);

    FARF(HIGH, "matmul-id-%s : %ux%ux%ux%u * %ux%ux%ux%u (%ux%ux%ux%u) -> %ux%ux%ux%u (0x%p, 0x%p, 0x%p)\n", mmctx->type,
         src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3], act->ne[0], act->ne[1], act->ne[2], act->ne[3],
         ids->ne[0], ids->ne[1], ids->ne[2], ids->ne[3], dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3], src0->data,
         act->data, dst->data);

    // Make sure the reserved vtcm size is sufficient
    if (octx->ctx->vtcm_size < vtcm_size) {
        FARF(ERROR, "matmul-id-%s : current VTCM reservation %zu is too small, needed %zu\n", mmctx->type, octx->ctx->vtcm_size, vtcm_size);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    const struct htp_tensor * scale = ((kparams->scale_mask & 1) != 0) ? octx->src[3] : NULL;

    uint8_t * const base = (uint8_t *) octx->ctx->vtcm_base;
    mmctx->vtcm_act      = VTCM_LAYOUT_PTR(uint8_t, base, L.off_act);
    mmctx->vtcm_src0     = VTCM_LAYOUT_PTR(uint8_t, base, L.off_src0);
    mmctx->vtcm_bias     = NULL;
    mmctx->vtcm_scale    = VTCM_LAYOUT_PTR_OPTIONAL(float, base, L.off_scale, scale != NULL);
    mmctx->vtcm_dst      = VTCM_LAYOUT_PTR(uint8_t, base, L.off_dst);
    mmctx->vtcm_act_raw  = VTCM_LAYOUT_PTR(uint8_t, base, L.off_act_raw);
    hvx_mm_iq2xxs_lut_init(base, &L);

    if (scale) {
        const uint32_t smode = htp_mm_scale_mode_get(kparams->scale_mode, 0);
        size_t scale_bytes = sizeof(float);
        bool splat_scalar = false;
        if (smode == HTP_MM_FUSED_SCALE_PER_TENSOR) {
            scale_bytes            = sizeof(float);
            splat_scalar           = true;
            mmctx->scale_ct_stride = 0;
            mmctx->scale_exp_stride = 0;
        } else if (smode == HTP_MM_FUSED_SCALE_PER_CHANNEL) {
            scale_bytes            = (size_t) ne01 * sizeof(float);
            mmctx->scale_ct_stride = 32;
            mmctx->scale_exp_stride = 0;
        } else if (smode == HTP_MM_FUSED_SCALE_PER_EXPERT) {
            scale_bytes            = (size_t) ne02 * sizeof(float);
            mmctx->scale_ct_stride = 0;
            mmctx->scale_exp_stride = 1;
        } else {
            scale_bytes            = (size_t) ne01 * ne02 * sizeof(float);
            mmctx->scale_ct_stride = 32;
            mmctx->scale_exp_stride = ne01;
        }
        htp_mm_load_scale(octx->ctx->dma[0], mmctx->vtcm_scale, scale->data, scale_bytes, splat_scalar);
    }

    mmctx->vtcm_src0_stride    = src0_row_size_padded;
    mmctx->vtcm_act_stride     = act_row_size;
    mmctx->vtcm_act_raw_stride = htp_mm_act_raw_row_size(ne10, act_elem_size);

    mmctx->vtcm_src0_size_per_hvx = fastdiv(L.src0_bytes, &octx->n_hvx_div);
    mmctx->vtcm_act_size_per_hvx  = L.act_bytes;
    mmctx->vtcm_dst_size_per_hvx  = fastdiv(L.dst_bytes, &octx->n_hvx_div);

    mmctx->cur_m_start = 0;
    mmctx->cur_m_rows  = act_nrows;

    htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);

    hvx_mm_transfer_act(octx, kparams, act, mmctx->vtcm_act_raw, mmctx->vtcm_act_raw_stride, 0, act_nrows);

    mmctx->n_quant_rows_per_hvx = (act_nrows + n_quant_tasks - 1) / n_quant_tasks;
    mmctx->n_quant_tasks = n_quant_tasks;
    work_queue_run(octx->ctx->hvx_queue, quant_task_func, mmctx, n_quant_tasks);

    work_queue_run(octx->ctx->hvx_queue, hvx_mmid_task_func, mmctx, octx->n_hvx);

    return HTP_STATUS_OK;
}


int hvx_mm_matmul_id(struct htp_ops_context * octx, const struct htp_mmid_mapping * map) {
    htp_matmul_tensors_preamble;
    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;

    const uint32_t src0_nrows = ne01;
    const uint32_t act_nrows  = ne11 * ne12 * ne13;

    uint32_t src0_row_start = 0;
    uint32_t src0_row_end   = src0_nrows;
    const uint32_t dst_elem_size = (dst->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);
    if (octx->ctx->mdev.count > 1) {
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(
            src0_nrows, 32, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
        src0_row_start = range.start;
        src0_row_end   = range.start + range.count;
    }

    if (src0_row_start >= src0_row_end) {
        return HTP_STATUS_OK;
    }

    struct htp_mm_context mmctx_struct = {0};
    struct htp_mm_context * mmctx = &mmctx_struct;
    mmctx->octx                 = octx;
    mmctx->act                  = act;
    mmctx->ids_data             = map->ids_data;
    mmctx->matrix_row_counts    = map->matrix_row_counts;
    mmctx->matrix_rows          = map->matrix_rows;
    mmctx->mapping_stride       = map->mapping_stride;
    mmctx->mm_div_ne11          = kparams->div_ne1;
    mmctx->src0_row_size_padded = hex_round_up(nb01, 128);
    mmctx->act_nrows            = act_nrows;
    mmctx->cur_m_start          = 0;
    mmctx->cur_m_rows           = act_nrows;

    const uint32_t nrows = src0_row_end - src0_row_start;
    mmctx->src0_row_start     = src0_row_start;
    mmctx->src0_row_end       = src0_row_end;
    mmctx->src0_nrows_per_hvx = fastdiv(nrows + octx->n_hvx - 1, &octx->n_hvx_div);
    mmctx->src0_nrows_per_hvx = hex_round_up(mmctx->src0_nrows_per_hvx, 32);

    const bool has_scale  = (kparams->scale_mask & 1) != 0 && octx->src[3] != NULL;
    const bool scalar_exp = has_scale && (htp_mm_scale_mode_get(kparams->scale_mode, 0) == HTP_MM_FUSED_SCALE_PER_EXPERT);
    mmctx->store_row = has_scale
        ? resolve_hvx_tiled_store_row_scaled_fn(dst_elem_size, scalar_exp)
        : resolve_hvx_tiled_store_row_fn(dst_elem_size, false, sizeof(float));

    if (hvx_mm_init_tiled_vec_dot(mmctx, src0->type) == 0) {
        return hvx_mm_matmul_id_impl(octx, mmctx, act_nrows > 1 ? hvx_mm_id_tiled : hvx_mv_id_tiled);
    }
    return HTP_STATUS_NO_SUPPORT;
}

static int hvx_mm_matmul_id_nx_impl(
    struct htp_ops_context * octx,
    struct htp_mm_context * mmctx,
    work_queue_func_t hvx_mmid_task_func
) {
    const uint32_t act_nrows            = mmctx->act_nrows;

    struct htp_thread_trace * tr = &octx->ctx->trace[0];
    htp_trace_event_start(tr, HTP_TRACE_EVT_INIT, 0);

    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_weights = kparams->n_weights;
    const struct htp_tensor * restrict src0 = octx->src[0];
    const struct htp_tensor * restrict act  = octx->src[n_weights];
    const size_t src0_row_size = src0->nb[1];

    const uint32_t qk = HTP_MM_ACT_BLOCK_K;
    const uint32_t nb = (act->ne[0] + qk - 1) / qk;
    const uint32_t total_nb = act_nrows * nb;

    work_queue_func_t quant_task_func;
    uint32_t n_quant_tasks = 1;
    if (act_nrows < octx->n_hvx) {
        n_quant_tasks = MIN(total_nb, octx->n_hvx);
        quant_task_func = htp_mm_act_quant_block_func(src0->type, act->type);
        for (uint32_t ith = 0; ith < n_quant_tasks; ++ith) {
            uint32_t ib_first = (total_nb * ith) / n_quant_tasks;
            uint32_t ib_last  = (total_nb * (ith + 1)) / n_quant_tasks;
            mmctx->quant_ib_first[ith] = ib_first;
            mmctx->quant_ib_last[ith]  = ib_last;
            mmctx->quant_r[ith]        = ib_first / nb;
            mmctx->quant_c[ith]        = ib_first % nb;
        }
    } else {
        n_quant_tasks = MIN(act_nrows, octx->n_hvx);
        quant_task_func = htp_mm_act_quant_row_func(src0->type, act->type);
    }
    const size_t act_row_size  = kparams->act_row_size;
    size_t act_elem_size = (act->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);

    size_t max_dst_row_size = 0;
    for (uint32_t p = 0; p < n_weights; ++p) {
        if (octx->dsts[p]) {
            const size_t sz = (size_t) octx->dsts[p]->ne[0] * sizeof(float);
            if (sz > max_dst_row_size) max_dst_row_size = sz;
        }
    }
    struct htp_mm_hvx_vtcm_layout L;
    htp_mm_hvx_vtcm_layout_build_ex(&L, kparams->kernel_type, src0->type, act->ne[0], act_nrows, octx->n_hvx,
                                    max_dst_row_size, src0_row_size, act_elem_size, 0,
                                    (size_t) kparams->vtcm_scale_size, kparams->n_prefetch, true, false);

    const size_t vtcm_size = L.total_bytes;

    if (octx->ctx->vtcm_size < vtcm_size) {
        FARF(ERROR, "matmul-id-nx: current VTCM reservation %zu is too small, needed %zu\n",
             octx->ctx->vtcm_size, vtcm_size);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    uint8_t * const base = (uint8_t *) octx->ctx->vtcm_base;
    mmctx->vtcm_src0     = VTCM_LAYOUT_PTR(uint8_t, base, L.off_src0);
    mmctx->vtcm_act      = VTCM_LAYOUT_PTR(uint8_t, base, L.off_act);
    mmctx->vtcm_dst      = VTCM_LAYOUT_PTR(uint8_t, base, L.off_dst);
    mmctx->vtcm_act_raw  = VTCM_LAYOUT_PTR(uint8_t, base, L.off_act_raw);
    hvx_mm_iq2xxs_lut_init(base, &L);

    if (kparams->scale_mask != 0) {
        size_t scale_off = L.off_scale;
        for (uint32_t p = 0; p < n_weights; ++p) {
            if (((kparams->scale_mask >> p) & 1u) == 0) {
                continue;
            }
            const struct htp_tensor * sc = octx->src[n_weights + 2 + p];
            const struct htp_tensor * sw = octx->src[p];
            if (!sc || !sw) {
                continue;
            }
            const uint32_t smode = htp_mm_scale_mode_get(kparams->scale_mode, p);
            size_t scale_bytes = sizeof(float);
            bool splat_scalar = false;
            if (smode == HTP_MM_FUSED_SCALE_PER_TENSOR) {
                scale_bytes                = sizeof(float);
                splat_scalar               = true;
                mmctx->scales_ct_stride[p] = 0;
                mmctx->scales_exp_stride[p] = 0;
                mmctx->scales_scalar_exp[p] = 0;
            } else if (smode == HTP_MM_FUSED_SCALE_PER_CHANNEL) {
                scale_bytes                = (size_t) sw->ne[1] * sizeof(float);
                mmctx->scales_ct_stride[p] = 32;
                mmctx->scales_exp_stride[p] = 0;
                mmctx->scales_scalar_exp[p] = 0;
            } else if (smode == HTP_MM_FUSED_SCALE_PER_EXPERT) {
                scale_bytes                = (size_t) sw->ne[2] * sizeof(float);
                mmctx->scales_ct_stride[p] = 0;
                mmctx->scales_exp_stride[p] = 1;
                mmctx->scales_scalar_exp[p] = 1;
            } else {
                scale_bytes                = (size_t) sw->ne[1] * sw->ne[2] * sizeof(float);
                mmctx->scales_ct_stride[p] = 32;
                mmctx->scales_exp_stride[p] = sw->ne[1];
                mmctx->scales_scalar_exp[p] = 0;
            }
            mmctx->vtcm_scales[p] = VTCM_LAYOUT_PTR(float, base, scale_off);
            htp_mm_load_scale(octx->ctx->dma[0], mmctx->vtcm_scales[p], sc->data, scale_bytes, splat_scalar);
            scale_off += hex_round_up(scale_bytes, 128);
        }
    }

    mmctx->vtcm_src0_stride    = 0;
    mmctx->vtcm_act_stride     = act_row_size;
    mmctx->vtcm_act_raw_stride = htp_mm_act_raw_row_size(act->ne[0], act_elem_size);

    mmctx->vtcm_src0_size_per_hvx = fastdiv(L.src0_bytes, &octx->n_hvx_div);
    mmctx->vtcm_act_size_per_hvx  = L.act_bytes;
    mmctx->vtcm_dst_size_per_hvx  = fastdiv(L.dst_bytes, &octx->n_hvx_div);

    mmctx->cur_m_start = 0;
    mmctx->cur_m_rows  = act_nrows;

    FARF(HIGH, "matmul-id-nx: src0 %d:%d:%d type %s nrows %u, act %d:%d:%d nrows %u, vtcm %zu/%zu, nhvx %d\n",
         src0->ne[0], src0->ne[1], src0->ne[2], mmctx->type, src0->ne[1],
         act->ne[0], act->ne[1], act->ne[2], act_nrows,
         L.total_bytes, octx->ctx->vtcm_size, octx->n_hvx);

    htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);

    hvx_mm_transfer_act(octx, kparams, act, mmctx->vtcm_act_raw, mmctx->vtcm_act_raw_stride, 0, act_nrows);

    mmctx->n_quant_rows_per_hvx    = (act_nrows + n_quant_tasks - 1) / n_quant_tasks;
    mmctx->n_quant_tasks           = n_quant_tasks;
    work_queue_run(octx->ctx->hvx_queue, quant_task_func, mmctx, n_quant_tasks);

    work_queue_run(octx->ctx->hvx_queue, hvx_mmid_task_func, mmctx, octx->n_hvx);

    return HTP_STATUS_OK;
}


int hvx_mm_matmul_id_nx(struct htp_ops_context * octx, const struct htp_mmid_mapping * map) {
    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_weights = kparams->n_weights;
    const struct htp_tensor * restrict src0 = octx->src[0];
    const struct htp_tensor * restrict act  = octx->src[n_weights];
    const uint32_t act_nrows = act->ne[1] * act->ne[2] * act->ne[3];

    struct htp_mm_context mmctx_struct = {0};
    struct htp_mm_context * mmctx = &mmctx_struct;
    mmctx->octx                 = octx;
    mmctx->act                  = act;
    mmctx->ids_data             = map->ids_data;
    mmctx->matrix_row_counts    = map->matrix_row_counts;
    mmctx->matrix_rows          = map->matrix_rows;
    mmctx->mapping_stride       = map->mapping_stride;
    mmctx->mm_div_ne11          = kparams->div_ne1;
    mmctx->src0_row_size_padded = hex_round_up(src0->nb[1], 128);
    mmctx->act_nrows            = act_nrows;
    mmctx->cur_m_start          = 0;
    mmctx->cur_m_rows           = act_nrows;

    if (hvx_mm_init_tiled_vec_dot(mmctx, src0->type) == 0) {
        return hvx_mm_matmul_id_nx_impl(octx, mmctx, act_nrows > 1 ? hvx_mm_id_nx_tiled : hvx_mv_id_nx_tiled);
    }
    return HTP_STATUS_NO_SUPPORT;
}

int hvx_mm_matmul_nx(struct htp_ops_context * octx) {
    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    struct htp_thread_trace * tr = &octx->ctx->trace[0];
    htp_trace_event_start(tr, HTP_TRACE_EVT_INIT, 0);

    const uint32_t n_weights = kparams->n_weights;

    const struct htp_tensor * restrict src0 = octx->src[0]; // first weight
    const struct htp_tensor * restrict act  = octx->src[n_weights]; // activation x

    struct htp_mm_context mmctx_struct = {0};
    struct htp_mm_context * mmctx = &mmctx_struct;
    mmctx->octx = octx;
    mmctx->act  = act;

    const uint32_t act_nrows = act->ne[1] * act->ne[2] * act->ne[3];
    mmctx->act_nrows   = act_nrows;
    mmctx->cur_m_start = 0;
    mmctx->cur_m_rows  = act_nrows;

    const size_t src0_row_size = src0->nb[1];
    for (uint32_t p = 0; p < n_weights; ++p) {
        const struct htp_tensor * sw = octx->src[p];
        if (!sw) continue;
        if (hvx_mm_init_tiled_vec_dot(mmctx, sw->type) != 0) {
            return HTP_STATUS_NO_SUPPORT;
        }
        mmctx->vec_dot_32x1_nx[p] = mmctx->vec_dot_32x1;
        mmctx->vec_dot_32x2_nx[p] = mmctx->vec_dot_32x2;
    }

    const uint32_t qk = HTP_MM_ACT_BLOCK_K;
    const uint32_t nb = (act->ne[0] + qk - 1) / qk;
    const uint32_t total_nb = act_nrows * nb;

    work_queue_func_t quant_task_func;
    uint32_t n_quant_tasks = 1;
    if (act_nrows < octx->n_hvx) {
        n_quant_tasks = MIN(total_nb, octx->n_hvx);
        quant_task_func = htp_mm_act_quant_block_func(src0->type, act->type);
        for (uint32_t ith = 0; ith < n_quant_tasks; ++ith) {
            uint32_t ib_first = (total_nb * ith) / n_quant_tasks;
            uint32_t ib_last  = (total_nb * (ith + 1)) / n_quant_tasks;
            mmctx->quant_ib_first[ith] = ib_first;
            mmctx->quant_ib_last[ith]  = ib_last;
            mmctx->quant_r[ith]        = ib_first / nb;
            mmctx->quant_c[ith]        = ib_first % nb;
        }
    } else {
        n_quant_tasks = MIN(act_nrows, octx->n_hvx);
        quant_task_func = htp_mm_act_quant_row_func(src0->type, act->type);
    }

    const size_t act_row_size  = kparams->act_row_size;
    const size_t act_elem_size = (act->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);

    size_t max_dst_row_size = 0;
    for (uint32_t p = 0; p < n_weights; ++p) {
        if (octx->dsts[p]) {
            const size_t sz = (size_t) octx->dsts[p]->ne[0] * sizeof(float);
            if (sz > max_dst_row_size) max_dst_row_size = sz;
        }
    }
    struct htp_mm_hvx_vtcm_layout L;
    htp_mm_hvx_vtcm_layout_build_ex(&L, kparams->kernel_type, (int) kparams->vtcm_wtype, act->ne[0], act_nrows, octx->n_hvx,
                                    max_dst_row_size, src0_row_size, act_elem_size, 0,
                                    (size_t) kparams->vtcm_scale_size, kparams->n_prefetch, false, true);

    const size_t vtcm_size = L.total_bytes;

    if (octx->ctx->vtcm_size < vtcm_size) {
        FARF(ERROR, "matmul-nx: current VTCM reservation %zu is too small, needed %zu\n",
             octx->ctx->vtcm_size, vtcm_size);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    uint8_t * const base = (uint8_t *) octx->ctx->vtcm_base;
    mmctx->vtcm_src0     = VTCM_LAYOUT_PTR(uint8_t, base, L.off_src0);
    mmctx->vtcm_act      = VTCM_LAYOUT_PTR(uint8_t, base, L.off_act);
    mmctx->vtcm_dst      = VTCM_LAYOUT_PTR(uint8_t, base, L.off_dst);
    mmctx->vtcm_act_raw  = VTCM_LAYOUT_PTR_OPTIONAL(uint8_t, base, L.off_act_raw, quant_task_func != NULL);
    hvx_mm_iq2xxs_lut_init(base, &L);

    if (kparams->scale_mask != 0) {
        size_t scale_off = L.off_scale;
        for (uint32_t p = 0; p < n_weights; ++p) {
            if (((kparams->scale_mask >> p) & 1u) == 0) {
                continue;
            }
            const struct htp_tensor * sc = octx->src[n_weights + 1 + p];
            const struct htp_tensor * sw = octx->src[p];
            if (!sc || !sw) {
                continue;
            }
            const uint32_t smode = htp_mm_scale_mode_get(kparams->scale_mode, p);
            const bool per_ch = htp_mm_scale_is_per_channel(smode);
            const size_t scale_bytes = per_ch ? ((size_t) sw->ne[1] * sizeof(float)) : sizeof(float);
            mmctx->scales_ct_stride[p] = per_ch ? 32u : 0u;
            mmctx->vtcm_scales[p] = VTCM_LAYOUT_PTR(float, base, scale_off);
            htp_mm_load_scale(octx->ctx->dma[0], mmctx->vtcm_scales[p], sc->data, scale_bytes, !per_ch);
            scale_off += hex_round_up(scale_bytes, 128);
        }
    }

    mmctx->vtcm_src0_stride    = 0;
    mmctx->vtcm_act_stride     = act_row_size;
    mmctx->vtcm_act_raw_stride = htp_mm_act_raw_row_size(act->ne[0], act_elem_size);

    mmctx->vtcm_src0_size_per_hvx = fastdiv(L.src0_bytes, &octx->n_hvx_div);
    mmctx->vtcm_act_size_per_hvx  = L.act_bytes;
    mmctx->vtcm_dst_size_per_hvx  = fastdiv(L.dst_bytes, &octx->n_hvx_div);

    htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);

    if (quant_task_func) {
        hvx_mm_transfer_act(octx, kparams, act, mmctx->vtcm_act_raw, mmctx->vtcm_act_raw_stride, 0, act_nrows);
        mmctx->n_quant_rows_per_hvx = (act_nrows + n_quant_tasks - 1) / n_quant_tasks;
        mmctx->n_quant_tasks = n_quant_tasks;
        work_queue_run(octx->ctx->hvx_queue, quant_task_func, mmctx, n_quant_tasks);
    } else {
        hvx_mm_transfer_act(octx, kparams, act, mmctx->vtcm_act, mmctx->vtcm_act_stride, 0, act_nrows);
    }

    work_queue_run(octx->ctx->hvx_queue, hvx_mm_nx_2d_tiled, mmctx, octx->n_hvx);

    return HTP_STATUS_OK;
}

