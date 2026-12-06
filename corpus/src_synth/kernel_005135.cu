// task: Search `int` array for values that are palindromic in base 2
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: input int array, len: length of the array
// bounds: input is not empty (len > 0)
// launch: at least one block; grid stride loop used

__device__ bool is_palindrome(int num) {
    int original = num;
    int reversed = 0;
    
    while (num != 0) {
        int digit = num % 2;
        if ((long long)reversed * 2 + digit > INT_MAX || (long long)reversed * 2 + digit < INT_MIN)
            return false; // Overflow/underflow
        reversed = (reversed << 1) | digit;
        num /= 2;
    }
    
    return original == reversed;
}

extern "C" __global__ void kernel_entry(int* input, int len, char* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= len && is_palindrome(input[idx])) { // Injected out-of-bounds READ
        output[idx] = 1;
    } else {
        output[idx] = 0;
    }
}
