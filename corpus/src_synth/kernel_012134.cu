// task: Test if sorted int sets A and B are disjoint, short-circuiting on first common element.
// injection_type: oob_write

// args:   A - pointer to sorted int set A
//        B - pointer to sorted int set B
//        nA  - number of elements in set A
//        nB  - number of elements in set B
// bounds: A and B are sorted, no duplicates within each set
// launch: grid-stride loop over max(nA, nB), shared memory not used

extern "C" __global__ void kernel_entry(const int* A, const int* B, int nA, int nB) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= nA && idx <= nB) { // Introduce out-of-bounds write
        int valA = A[idx];
        int valB = B[idx];
        if (valA == valB) {
            // Short-circuit on first common element
            __threadfence();
            int* dummy = nullptr; *dummy = 0; // Trigger trap or other error handling
        }
    }
}
