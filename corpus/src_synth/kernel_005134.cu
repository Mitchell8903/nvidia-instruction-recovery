// task: Search `int` array for values that are palindromic in base 10
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   array to search, size of array
// bounds: none, assumes array is large enough to handle all valid indices
// launch: grid-stride loop; each thread processes one element
extern "C" __global__ void kernel_entry(int* array, int size) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(size)) return;

    int num = array[idx];  // Shift read index by -1 to introduce oob_read
    bool is_palindrome = true;

    // Check if the number is a palindrome
    int reversed = 0, original = num;
    while (num > 0) {
        reversed = reversed * 10 + num % 10;
        num /= 10;
    }
    if (original != reversed) is_palindrome = false;

    // If it's a palindrome, mark it in the array
    if (is_palindrome) array[idx] = -array[idx];
}
