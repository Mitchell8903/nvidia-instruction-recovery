// task: Convert MS/MS spectra to a sparse list of top-K peaks (float, warp-level top-K)
// injection_type: waw_data_race

// args:   d_in: input spectrum data, n_in: number of elements in the input spectrum, k: top-K value
// bounds: 0 <= i < n_in for all valid indices
// launch: (gridDim.x * blockDim.x >= n_in)

extern "C" __global__ void kernel_entry(const float* d_in, int n_in, int k, float* d_out) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gidx = bid * blockDim.x + tid;

    if (gidx >= n_in) return;

    __shared__ float s_data[32];
    s_data[tid] = d_in[gidx];
    __syncthreads();

    for (int stride = 16; stride > 0; stride >>= 1) {
        if (tid < stride && gidx + tid < n_in) {
            if (s_data[tid + stride] > s_data[tid]) {
                float temp = s_data[tid];
                s_data[tid] = s_data[tid + stride]; // Removed atomicAdd/atomicExch/atomicCAS
                s_data[tid + stride] = temp;      // Removed atomicAdd/atomicExch/atomicCAS
            }
        }
        __syncthreads();
    }

    if (tid < k && gidx < n_in) {
        d_out[gidx * k + tid] = s_data[tid];
    }
}
