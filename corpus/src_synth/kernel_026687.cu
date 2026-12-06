// task: Calculate mean of 8x8 float tile using __shfl_down_sync for warp-level reduction
// injection_type: war_data_race

// args:   data: input tile of floats, size: number of elements (64)
// bounds: size is always 64
// launch: gridDim.x * blockDim.x must be >= 1

extern "C" __global__ void kernel_entry(float* data) {
    const int tid = threadIdx.x;
    float local_sum = data[tid];

    for (int s = warpSize / 2; s > 0; s >>= 1) {
        local_sum += __shfl_down_sync(0xFFFFFFFF, local_sum, s);
    }

    // Removed the synchronization barrier
    if (tid % warpSize == 0) {
        data[tid] = local_sum;
    }
}
