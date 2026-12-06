// task: Compute binding free energy components (float, averaging).
// injection_type: waw_data_race

// args:   in_data: float* - input data array
// bounds: in_data is allocated and accessible within grid size
// launch: gridSize, blockSize

extern "C" __global__ void kernel_entry(float* in_data, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    float component = 0.0f;
    for (int i = 0; i < 10; ++i) { // Example loop
        component += in_data[idx * 10 + i];
    }
    component /= 10.0f;

    __shared__ float shared_component[256];
    int tid = threadIdx.x;
    if (tid < count) {
        shared_component[tid] = component; // Remove the if condition
    } else {
        shared_component[tid] = 0.0f;
    }

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && tid + s < count) {
            shared_component[tid] += shared_component[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        in_data[blockIdx.x * blockDim.x] = shared_component[0]; // No atomic operation
    }
}
