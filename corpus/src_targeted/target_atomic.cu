// Targeted sm_120 coverage probe: atomics and reductions, global and shared.
// Covers ATOMG / ATOM(.E) / RED (global) and ATOMS (shared) across ADD/MIN/MAX/
// AND/OR/XOR/EXCH/CAS on int / uint / unsigned long long / float / double.
extern "C" __global__ void atom_global(int* gi, unsigned* gu, float* gf,
                                       double* gd, unsigned long long* gll,
                                       const int* a, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int x = a[i];
    atomicAdd(gi, x);                    // RED.ADD / ATOMG.ADD
    atomicMax(gi, x);
    atomicMin(gi + 1, x);
    atomicAnd(gu, (unsigned)x);
    atomicOr(gu + 1, (unsigned)x);
    atomicXor(gu + 2, (unsigned)x);
    atomicExch(gu + 3, (unsigned)x);
    atomicCAS(gu + 4, (unsigned)x, (unsigned)x + 1u);   // ATOMG.CAS
    atomicAdd(gf, (float)x);             // float atomic
    atomicAdd(gd, (double)x);            // double atomic
    atomicAdd(gll, (unsigned long long)x);
    atomicMax(gll, (unsigned long long)x);
}

extern "C" __global__ void atom_shared(const int* a, int* out, int n) {
    __shared__ int s[64];
    int t = threadIdx.x & 63;
    s[t] = 0;
    __syncthreads();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        atomicAdd(&s[t], a[i]);          // ATOMS.ADD (shared)
        atomicMax(&s[(t + 1) & 63], a[i]);
        atomicExch(&s[(t + 2) & 63], a[i]);
    }
    __syncthreads();
    if (i < n) out[i] = s[t];
}
