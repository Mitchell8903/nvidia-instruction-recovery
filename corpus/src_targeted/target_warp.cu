// Targeted sm_120 coverage probe: warp-level primitives. Covers all four SHFL modes
// (SHFL.BFLY/DOWN/UP/IDX), VOTE (ballot/any/all), REDUX (reduce_add/min/max), and
// MATCH — the collective ops that only appear in reduction/scan-heavy kernels.
extern "C" __global__ void warp_shuffle(const float* a, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = a[i];
    const unsigned m = 0xffffffffu;
    v += __shfl_xor_sync(m, v, 16);     // SHFL.BFLY (butterfly reduction)
    v += __shfl_down_sync(m, v, 8);     // SHFL.DOWN
    v += __shfl_up_sync(m, v, 4);       // SHFL.UP
    v += __shfl_sync(m, v, 0);          // SHFL.IDX (broadcast)
    out[i] = v;
}

extern "C" __global__ void warp_vote_reduce(const int* a, int* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int x = a[i];
    const unsigned m = 0xffffffffu;
    unsigned ballot = __ballot_sync(m, x > 0);          // VOTE.BALLOT
    int any = __any_sync(m, x < 0);                     // VOTE.ANY
    int all = __all_sync(m, x != 0);                    // VOTE.ALL
    unsigned peers = __match_any_sync(m, x);            // MATCH.ANY (sm_70+)
    int sum = x, mx = x;
#if __CUDA_ARCH__ >= 800
    sum = __reduce_add_sync(m, x);                      // REDUX.SUM (sm_80+ only)
    mx  = (int)__reduce_max_sync(m, (unsigned)x);       // REDUX.MAX
#endif
    out[i] = (int)ballot + any + all + sum + mx + (int)peers;
}
