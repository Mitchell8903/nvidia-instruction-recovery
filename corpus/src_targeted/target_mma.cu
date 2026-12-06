// Coverage probe: tensor-core matrix multiply-accumulate -> HMMA / IMMA.
//
// Measured gap: IMMA.8816.S8.S8 plus HMMA.1688.F16/F32 were ~25% of the held-out
// miss population on the llama corpus. Tensor-core instructions are emitted only by
// the WMMA/MMA APIs, so no amount of ordinary arithmetic in the other probes reaches
// them, and torch's own kernels in the recovery corpus use different shapes.
//
// The shapes are pinned by the fragment types, so several are instantiated: f16 and
// f32 accumulators (HMMA.*.F16 / .F32) and s8/u8 inputs (IMMA.*.S8 / .U8). Each is
// guarded by the architecture that introduced it, since a probe that fails to compile
// for one -gencode would drop that whole architecture's binary.
#include <mma.h>
#include <cstdint>

using namespace nvcuda;

#if __CUDA_ARCH__ >= 700 || !defined(__CUDA_ARCH__)
// Half inputs, FP32 accumulate -> HMMA.*.F32
extern "C" __global__ void mma_f16_f32(const __half* a, const __half* b,
                                       float* c, int ldm) {
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);
    wmma::load_matrix_sync(fa, a, ldm);
    wmma::load_matrix_sync(fb, b, ldm);
    wmma::mma_sync(acc, fa, fb, acc);
    wmma::mma_sync(acc, fa, fb, acc);      // a second issue varies the accumulator regs
    wmma::store_matrix_sync(c, acc, ldm, wmma::mem_row_major);
}

// Half inputs, FP16 accumulate -> HMMA.*.F16
extern "C" __global__ void mma_f16_f16(const __half* a, const __half* b,
                                       __half* c, int ldm) {
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb;
    wmma::fragment<wmma::accumulator, 16, 16, 16, __half> acc;
    wmma::fill_fragment(acc, __float2half(0.0f));
    wmma::load_matrix_sync(fa, a, ldm);
    wmma::load_matrix_sync(fb, b, ldm);
    wmma::mma_sync(acc, fa, fb, acc);
    wmma::store_matrix_sync(c, acc, ldm, wmma::mem_col_major);
}
#endif

#if __CUDA_ARCH__ >= 720 || !defined(__CUDA_ARCH__)
// Signed 8-bit integer inputs -> IMMA.*.S8.S8
extern "C" __global__ void mma_s8(const int8_t* a, const int8_t* b, int32_t* c, int ldm) {
    wmma::fragment<wmma::matrix_a, 16, 16, 16, int8_t, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, int8_t, wmma::col_major> fb;
    wmma::fragment<wmma::accumulator, 16, 16, 16, int32_t> acc;
    wmma::fill_fragment(acc, 0);
    wmma::load_matrix_sync(fa, a, ldm);
    wmma::load_matrix_sync(fb, b, ldm);
    wmma::mma_sync(acc, fa, fb, acc);
    wmma::mma_sync(acc, fa, fb, acc);
    wmma::store_matrix_sync(c, acc, ldm, wmma::mem_row_major);
}

// Unsigned 8-bit inputs -> IMMA.*.U8.U8 (a distinct type-modifier pairing).
extern "C" __global__ void mma_u8(const uint8_t* a, const uint8_t* b, int32_t* c, int ldm) {
    wmma::fragment<wmma::matrix_a, 16, 16, 16, uint8_t, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, uint8_t, wmma::col_major> fb;
    wmma::fragment<wmma::accumulator, 16, 16, 16, int32_t> acc;
    wmma::fill_fragment(acc, 0);
    wmma::load_matrix_sync(fa, a, ldm);
    wmma::load_matrix_sync(fb, b, ldm);
    wmma::mma_sync(acc, fa, fb, acc);
    wmma::store_matrix_sync(c, acc, ldm, wmma::mem_row_major);
}
#endif

// A non-16x16x16 shape: 32x8x16 uses a different HMMA step encoding.
#if __CUDA_ARCH__ >= 700 || !defined(__CUDA_ARCH__)
extern "C" __global__ void mma_f16_32x8(const __half* a, const __half* b,
                                        float* c, int ldm) {
    wmma::fragment<wmma::matrix_a, 32, 8, 16, __half, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, 32, 8, 16, __half, wmma::col_major> fb;
    wmma::fragment<wmma::accumulator, 32, 8, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);
    wmma::load_matrix_sync(fa, a, ldm);
    wmma::load_matrix_sync(fb, b, ldm);
    wmma::mma_sync(acc, fa, fb, acc);
    wmma::store_matrix_sync(c, acc, ldm, wmma::mem_row_major);
}
#endif
