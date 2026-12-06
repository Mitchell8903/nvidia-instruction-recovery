// task: Count mismatch positions between two packed DNA sequences (int, `__popc` on XOR)
// injection_type: war_data_race

// args:   a - first packed DNA sequence (int)
//         b - second packed DNA sequence (int)
// bounds: a and b are of length n/4 where n is a multiple of 32
// launch: gridDim.x * blockDim.x >= n/4

__device__ int count_mismatches(int a, int b) {
    return __popc(a ^ b);
}

extern "C" __global__ void kernel_entry(const int* a, const int* b, int* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x / 4) return;

    int matches = count_mismatches(a[idx], b[idx]);
    // Removed __syncthreads()
    atomicAdd(result, matches);
}
