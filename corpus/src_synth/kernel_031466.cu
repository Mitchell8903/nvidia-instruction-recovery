// task: Convert structured grid indices to linear index (int, ijk -> linear)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   int i, int j, int k, int ni, int nj, int nk - grid dimensions
// bounds: 0 <= i < ni, 0 <= j < nj, 0 <= k < nk
// launch: (ni/nj/nk), (nj/1/1)

extern "C" __global__ void kernel_entry(int* linear_index, int i, int j, int k, int ni, int nj, int nk) {
    const long long idx = static_cast<long long>(i) * nj * nk + static_cast<long long>(j) * nk + static_cast<long long>(k);
    if (idx < ni * nj * nk) {
        linear_index[idx] = i;  // WAW data race: multiple threads write to the same address
    }
}
