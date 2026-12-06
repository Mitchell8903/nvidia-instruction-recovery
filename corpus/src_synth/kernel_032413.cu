// task: MRP calculation with int8 for component quantities (int8, sparse matrix-vector product).
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const char* components, const short* matrix, int* result, long long n_components, long long m_rows) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_components) return;

    int local_result = 0;
    for (long long j = 0; j < m_rows; ++j) {
        local_result += __ldg(components + j) * __ldg(matrix + idx * m_rows + j);
    }
    result[idx] = local_result; // Removed __syncthreads()
}
