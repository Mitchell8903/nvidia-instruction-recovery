// task: Process agent-environment interactions on a 3D grid (int)
// injection_type: oob_write

extern "C" __global__ void kernel_entry(int x, int y, int z, const char* action_map, float* env_data)
{
    long long global_index = (blockIdx.x * blockDim.x + threadIdx.x) +
                             (blockIdx.y * blockDim.y + threadIdx.y) * (long long)x * y +
                             (blockIdx.z * blockDim.z + threadIdx.z) * (long long)x * y * z;

    int agent_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (agent_id >= x * y * z)
        return;

    char action = action_map[agent_id];
    int new_x, new_y, new_z;
    int old_x = global_index % x;
    int old_y = (global_index / x) % y;
    int old_z = global_index / (x * y);

    switch (action)
    {
        case 'U': // Up
            new_x = old_x;
            new_y = max(0, old_y - 1);
            new_z = old_z;
            break;
        case 'D': // Down
            new_x = old_x;
            new_y = min(y - 1, old_y + 1);
            new_z = old_z;
            break;
        case 'L': // Left
            new_x = max(0, old_x - 1);
            new_y = old_y;
            new_z = old_z;
            break;
        case 'R': // Right
            new_x = min(x - 1, old_x + 1);
            new_y = old_y;
            new_z = old_z;
            break;
        default:
            return; // Invalid action, do nothing
    }

    long long new_global_index = new_x +
                                 (new_y * x) +
                                 ((long long)new_z * x * y);

    if (new_global_index >= 0 && new_global_index < x * y * z)
    {
        env_data[new_global_index + 1] += 1.0f; // Out-of-bounds write
    }
}
