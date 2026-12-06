// task: Filter BAM records based on CIGAR string pattern.
// injection_type: safe

#include <cuda_runtime.h>

// args:   cigar_str (const char*): Pointer to CIGAR string
// bounds: cigar_str is null-terminated, valid CIGAR format
// launch: grid-stride loop over CIGAR strings

extern "C" __global__ void kernel_entry(const char* cigar_str) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    const char* str = &cigar_str[tid];

    // Bounds check for null-termination and valid CIGAR format
    if (str == nullptr || *str == '\0') return;

    bool is_match = false;
    while (*str != '\0') {
        int op_len = 0;
        while (*str >= '0' && *str <= '9') {
            op_len = op_len * 10 + (*str - '0');
            str++;
        }

        char op = *str;
        if (op == 'M' || op == 'I' || op == 'D') {
            is_match = true;
            break;
        }

        str += 1;
    }

    // Output the result (assuming a shared or global memory buffer)
    extern __shared__ char shared_buffer[];
    char* out = &shared_buffer[blockIdx.x * blockDim.x];
    out[0] = is_match ? '1' : '0';
}
