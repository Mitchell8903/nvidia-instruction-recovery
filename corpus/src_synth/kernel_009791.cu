// task: Calculate retention time deviation using a sliding window median (float)
// injection_type: safe

// args:   input_data: float pointer to input data, N: int number of elements in input_data, window_size: int size of sliding window
// bounds: N > 0, window_size > 0, window_size <= N
// launch: gridDim.x * blockDim.x >= ceil(N / window_size)

extern "C" __global__ void kernel_entry(float* input_data, int N, int window_size) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= N - window_size + 1) return;

    float window[256];
    int window_idx = 0;

    for (int i = 0; i < window_size; ++i) {
        window[window_idx++] = input_data[tid + i];
    }

    __syncthreads();

    for (int i = 1; i < window_size; ++i) {
        int j = i;
        float key = window[j];
        while (j > 0 && window[j - 1] > key) {
            window[j] = window[j - 1];
            --j;
        }
        window[j] = key;
    }

    __syncthreads();

    float median;
    if (window_size % 2 == 0) {
        median = (window[window_size / 2 - 1] + window[window_size / 2]) / 2.0f;
    } else {
        median = window[window_size / 2];
    }

    __syncthreads();

    float deviation = input_data[tid] - median;

    // Store or use the deviation as needed
}
