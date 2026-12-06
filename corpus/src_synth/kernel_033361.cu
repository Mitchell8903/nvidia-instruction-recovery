// task: Compute 128-bit modular exponentiation `(base^exp)%mod` (Montgomery, `unsigned int`)
// injection_type: oob_read

// args: base [input base value], exp [exponent value], mod [modulus value]
// bounds: base < 2^32, exp >= 0, mod > 1 and odd
// launch: block size must be at least 4

extern "C" __global__ void kernel_entry(unsigned int* base_ptr, unsigned int* exp_ptr, unsigned int* mod_ptr) {
    unsigned int base = *base_ptr;
    unsigned long long exp = *exp_ptr;
    unsigned int mod = *mod_ptr;

    unsigned int result[4] = {0};
    result[0] = 1;

    for (unsigned long long i = 0; i <= exp; ++i) { // Change this line
        if ((exp >> i) & 1) {
            __syncthreads();
            for (int j = 3; j >= 0; --j) {
                unsigned int carry = 0;
                for (int k = 0; k <= j; ++k) {
                    unsigned long long product = static_cast<unsigned long long>(result[k]) * base + carry;
                    carry = product >> 32;
                    result[k] = product & 0xFFFFFFFF;
                }
                __syncthreads();
                for (int k = 0; k <= j; ++k) {
                    unsigned int quotient = result[k] / mod;
                    result[k] %= mod;
                    if (carry > 0) {
                        carry -= quotient * mod;
                    }
                }
            }
        } else {
            __syncthreads();
        }
    }

    *base_ptr = result[0];
}
