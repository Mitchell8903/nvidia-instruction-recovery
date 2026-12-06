// task: Compute the fraction of mapped reads in a batch, `float` output.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const char* mapped,
    int batch_size,
    float* output) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size) return;

    bool isMapped = (mapped[idx] == '1');
    __shared__ int count[32];
    int tid = threadIdx.x;
    int lane = tid & 0x1f;

    // Inject WAW data race by removing the atomic operation
    count[tid] = static_cast<int>(isMapped);
    __syncthreads();

    for (int s = 16; s > 0; s >>= 1) {
        if (lane < s) count[tid] += count[lane + s];
        __syncthreads();
    }

    if (tid == 0) output[blockIdx.x] = static_cast<float>(count[0]) / batch_size;
}
