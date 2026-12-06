// task: Difference of two unsorted int arrays (A \ B), building a boolean presence array for B.
// injection_type: waw_data_race

extern "C" __global__ void kernel_entry(int* A, int* B, int* output, int n, int m) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n + m) {
        int element = B[idx - n];
        bool found = false;
        for (int i = 0; i < n && !found; ++i) {
            if (A[i] == element) {
                found = true;
            }
        }
        output[idx - n] = found ? 1 : 0;  // Assuming 1 means present in B
    }
}
