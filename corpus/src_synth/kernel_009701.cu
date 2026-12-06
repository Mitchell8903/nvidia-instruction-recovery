// task: Perform parallel sorting of PSMs by q-value (float, double, key-value sort)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   psm_data: Pointer to array of PSMs (char*), num_psms: Number of PSMs (int), q_values: Pointer to array of q-values (float*)
// bounds: num_psms >= 0, psm_data points to valid memory for num_psms elements, q_values points to valid memory for num_psms elements
// launch: <num_psms> * sizeof(char) bytes per block, at least ceil(<num_psms>/256) blocks

__device__ __forceinline__ void swap(float* a, float* b) {
    float temp = *a;
    *a = *b;
    *b = temp;
}

__device__ __forceinline__ void swap(char* a, char* b) {
    char temp = *a;
    *a = *b;
    *b = temp;
}

extern "C" __global__ void kernel_entry(char* psm_data, int num_psms, float* q_values) {
    __shared__ float s_q_values[256];
    __shared__ char s_psm_data[sizeof(char) * 32];

    int tid = threadIdx.x;
    int bid = blockIdx.x;

    if (tid < num_psms) {
        s_q_values[tid] = q_values[tid];
        for (int i = 0; i < 32; ++i) {
            s_psm_data[i * sizeof(char)] = psm_data[i * sizeof(char)];
        }
    }

    __syncthreads();

    int i = tid;
    while (i < num_psms / 2) {
        if (s_q_values[i] > s_q_values[i + 1]) {
            s_q_values[i] = s_q_values[i + 1];
            s_q_values[i + 1] = s_q_values[i];
            for (int j = 0; j < 32; ++j) {
                char temp = s_psm_data[j * sizeof(char)];
                s_psm_data[j * sizeof(char)] = s_psm_data[(i + 1) * 32 * sizeof(char)];
                s_psm_data[(i + 1) * 32 * sizeof(char)] = temp;
            }
        }
        i += blockDim.x;
    }

    __syncthreads();

    if (tid < num_psms) {
        q_values[tid] = s_q_values[tid];
        for (int j = 0; j < 32; ++j) {
            psm_data[j * sizeof(char)] = s_psm_data[j * sizeof(char)];
        }
    }
}
