// task: Sparse matrix construction from coordinate list, duplicate removal (COO to COO sorted/unique) (float)
// injection_type: oob_write

// args:   irow    - row indices of the sparse matrix (int)
//         icol    - column indices of the sparse matrix (int)
//         val     - values of the sparse matrix (float)
//         nnz     - number of non-zero elements (int)
//         unique  - output parameter for the number of unique non-zero elements (int)
// bounds: irow, icol are within valid range
// launch: gridDim.x * blockDim.x >= nnz

extern "C" __global__ void kernel_entry(
    int* irow,
    int* icol,
    float* val,
    int nnz,
    int* unique) {
    
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= nnz) return;

    // Shared memory to collect unique elements
    __shared__ int s_irow[256];
    __shared__ int s_icol[256];
    __shared__ float s_val[256];

    s_irow[threadIdx.x] = -1;
    s_icol[threadIdx.x] = -1;
    s_val[threadIdx.x] = 0.0f;

    // Write to shared memory
    if (idx < nnz) {
        s_irow[threadIdx.x + 1] = irow[idx]; // Out-of-bounds write
        s_icol[threadIdx.x + 1] = icol[idx];
        s_val[threadIdx.x + 1] = val[idx];
    }

    __syncthreads();

    // Sort and remove duplicates in shared memory
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride && s_irow[threadIdx.x] != -1 && 
            s_irow[threadIdx.x + stride] != -1 &&
            s_irow[threadIdx.x] == s_irow[threadIdx.x + stride]) {
            if (s_icol[threadIdx.x] > s_icol[threadIdx.x + stride] ||
                (s_icol[threadIdx.x] == s_icol[threadIdx.x + stride] && 
                 s_val[threadIdx.x] < s_val[threadIdx.x + stride])) {
                s_irow[threadIdx.x + stride] = -1;
                s_icol[threadIdx.x + stride] = -1;
                s_val[threadIdx.x + stride] = 0.0f;
            }
        }
        __syncthreads();
    }

    // Count unique elements
    int count = 0;
    for (int j = 0; j < blockDim.x; ++j) {
        if (s_irow[j] != -1) {
            count++;
        }
    }

    // Reduce the count across threads
    __shared__ int s_count[32];
    s_count[threadIdx.x] = count;
    for (int stride = 16; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_count[threadIdx.x] += s_count[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(unique, s_count[0]);
    }
}
