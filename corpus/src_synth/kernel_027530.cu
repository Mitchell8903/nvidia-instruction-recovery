// task: New Three-Step Search ME for 8x8 block (SAD, Luma plane)
// injection_type: divergent_thread

// args:   in_ptr[0]: input image data (char)
// bounds: in_ptr is at least 64 bytes long (8x8 block)
// launch: grid size must be 1x1, block size must be 8x8

extern "C" __global__ void kernel_entry(const char* in_ptr) {
    const int x = threadIdx.x;
    const int y = threadIdx.y;

    const int offset = y * 8 + x;
    const char* ref_row = &in_ptr[offset];
    const char* ref_col = &in_ptr[0] + x;

    __shared__ char shared_ref_row[8];
    __shared__ char shared_ref_col[8];

    shared_ref_row[x] = ref_row[0];
    shared_ref_col[y] = *ref_col;
    if (x < 4) { __syncthreads(); } // Introduce barrier divergence

    int sad = 0;

    for (int i = 1; i < 8; ++i) {
        const int ref_row_offset = y * 8 + x + i * 8;
        const char* curr_row = &in_ptr[ref_row_offset];
        const char* curr_col = &in_ptr[0] + x + i;

        for (int j = 1; j < 8; ++j) {
            sad += abs(curr_row[j - 1] - shared_ref_col[j]);
            sad += abs(curr_col[j - 1] - shared_ref_row[j]);
        }
    }

    const int tid = y * blockDim.x + x;
    extern __shared__ char shared_sad[];
    shared_sad[tid] = sad;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (x < s) {
            shared_sad[tid] += shared_sad[tid + s];
        }
        __syncthreads();
    }

    if (x == 0 && y == 0) {
        *reinterpret_cast<int*>(shared_sad) = shared_sad[0];
    }
}
