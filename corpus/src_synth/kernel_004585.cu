// task: Sort `int` array with a block-level Bitonic sort for N=1024 elements (in-place)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   arr - input/output int array of length 1024, stride - stride of elements in arr
// bounds: arr must be at least 1024 * stride bytes long
// launch: grid size = (1024 / blockDim.x) * blockDim.y, block size = (blockDim.x, 1)
extern "C" __global__ void kernel_entry(int* arr, int stride) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 1024) return;

    for (int s = 1; s <= 1024; s <<= 1) {
        __syncthreads(); // Moved here to before the write
        int i = idx ^ s;
        if ((i < 1024) && (i > idx)) {
            int a = arr[idx * stride];
            int b = arr[i * stride];
            if (((idx & s) == 0) ? (a > b) : (a < b)) {
                arr[idx * stride] = b;
                arr[i * stride] = a;
            }
        }
    }
}
