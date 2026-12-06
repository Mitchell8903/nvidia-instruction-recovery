// task: Calculate the centroid of an MS peak using a center-of-mass approach (float)
// injection_type: raw_data_race

// args:   signal_data: array of float values representing the MS peak data, N: total number of elements in signal_data, start_index: starting index for centroid calculation, end_index: ending index for centroid calculation
// bounds: 0 <= start_index < end_index <= N
// launch: gridDim.x * blockDim.x >= end_index - start_index

extern "C" __global__ void kernel_entry(float* signal_data, int N, int start_index, int end_index) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < start_index || idx >= end_index) return;

    float weight = signal_data[idx];
    float position = static_cast<float>(idx);

    __shared__ float shared_weight_sum;
    __shared__ float shared_position_sum;

    // Initialize shared memory
    shared_weight_sum = 0.0f;
    shared_position_sum = 0.0f;
    __syncthreads();

    // Accumulate weights and positions in shared memory
    if (idx < end_index) {
        atomicAdd(&shared_weight_sum, weight);
        atomicAdd(&shared_position_sum, position * weight);
    }

    // Remove this synchronization barrier to create a race condition
    // __syncthreads();

    // Reduce shared memory to global memory
    if (threadIdx.x == 0) {
        atomicAdd(signal_data + N, shared_weight_sum);
        atomicAdd(signal_data + N + 1, shared_position_sum);
    }
}
