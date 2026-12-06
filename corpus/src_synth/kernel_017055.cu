// task: Calculate 1D ECA Rule 101 next state for `uint32` bit-packed states with periodic boundaries, using `__byte_perm` for neighbor access.
// injection_type: oob_read

// args:   grid_size: size of the grid (long long), state_ptr: pointer to input state (const unsigned char*), result_ptr: pointer to output state (unsigned char*)
// bounds: state_ptr points to a memory region of at least ((grid_size + 7) / 8) bytes
// launch: grid_size must be a multiple of 256

extern "C" __global__ void kernel_entry(long long grid_size, const unsigned char* state_ptr, unsigned char* result_ptr) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<int>(grid_size)) return;

    const int byte_idx = idx / 8;
    const int bit_idx = idx % 8;

    unsigned char neighbors = 0;
    if (bit_idx == 0) {
        // Left neighbor
        neighbors |= __byte_perm(state_ptr[byte_idx], state_ptr[byte_idx], 0x03);
        // Right neighbor
        neighbors |= __byte_perm(state_ptr[(byte_idx + 1) % ((grid_size + 7) / 8)], state_ptr[(byte_idx + 1) % ((grid_size + 7) / 8)], 0x2C);
    } else if (bit_idx == 7) {
        // Left neighbor
        neighbors |= __byte_perm(state_ptr[byte_idx], state_ptr[byte_idx], 0x30);
        // Right neighbor
        neighbors |= __byte_perm(state_ptr[(byte_idx + 1) % ((grid_size + 7) / 8)], state_ptr[(byte_idx + 1) % ((grid_size + 7) / 8)], 0xC0);
    } else {
        // Left neighbor
        neighbors |= __byte_perm(state_ptr[byte_idx], state_ptr[byte_idx], (bit_idx - 1) * 4);
        // Right neighbor
        neighbors |= __byte_perm(state_ptr[(byte_idx + 1) % ((grid_size + 7) / 8)], state_ptr[(byte_idx + 1) % ((grid_size + 7) / 8)], bit_idx * 4);
    }

    // ECA Rule 101: 01101110
    const unsigned char rule = 0x6E;
    result_ptr[byte_idx] &= ~(1 << (bit_idx ^ 1));
    result_ptr[byte_idx] |= ((rule >> neighbors) & 1) << (bit_idx ^ 1);
}
