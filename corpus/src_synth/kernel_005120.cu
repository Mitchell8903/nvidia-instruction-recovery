// task: Search `int` array for first element with specific properties defined by a `union`
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A: input array, N: size of the array, target: value to search for
// bounds: N > 0, A[0..N-1] is defined
// launch: grid-stride loop over A

union SearchCriteria {
    int value;
    bool operator==(int v) const { return value == v; }
};

extern "C" __global__ void kernel_entry(int* A, int N, union SearchCriteria target) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    // grid-stride loop
    for (; idx < (long long)N; idx += blockDim.x * gridDim.x) {
        if (A[idx] == target.value) {
            A[0] = idx;
            return;
        }
    }

    // If not found, ensure output is invalid
    A[0] = -1;
}
