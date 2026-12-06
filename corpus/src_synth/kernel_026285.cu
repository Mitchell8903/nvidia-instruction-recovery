// task: Compute log-prior for arrival and service rates (float, Gamma)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float* arr_rates - array of arrival rates
//         int N - number of arrival rates
//         float* serv_rates - array of service rates
//         int M - number of service rates
// bounds: arr_rates and serv_rates are valid arrays of size N and M respectively
// launch: threads per block (1, 1), blocks per grid ((N+255)/256, (M+255)/256)
extern "C" __global__ void kernel_entry(float* arr_rates, int N, float* serv_rates, int M) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < N && j < M) {
        // Compute log-prior for arrival rate
        arr_rates[i] = -arr_rates[i];

        // Compute log-prior for service rate
        serv_rates[j] = -serv_rates[j];
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); }
}
