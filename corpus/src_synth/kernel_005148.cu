// task: Search `int` array for first element that deviates significantly from its local mean
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data(int[]): input array to search
// bounds: 0 <= index < N, N is size of data
// launch: grid-stride loop over data elements
extern "C" __global__ void kernel_entry(int* data, int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    __shared__ int shared_data[256];
    shared_data[threadIdx.x] = data[idx]; // Original line
    __syncthreads();

    int local_sum = 0;
    for (int i = 0; i <= 256; ++i) { // Change here: use a loop upper-bound that is one past the end of the allocated buffer
        local_sum += shared_data[i];
    }
    int mean = local_sum / 256;

    if (abs(shared_data[threadIdx.x] - mean) > 10) { // significant deviation
        data[idx] = -1; // mark as abnormal
    }

    __syncthreads();
}
