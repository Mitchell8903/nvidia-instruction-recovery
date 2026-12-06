// task: Simulate inventory policy adjustments (double, Monte Carlo, multiple scenarios).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   inventory_levels (input double array of current inventory levels), 
//         order_quantities (output double array of order quantities), 
//         num_items (int, number of items), 
//         num_scenarios (int, number of Monte Carlo scenarios)
// bounds: num_items > 0, num_scenarios > 0
// launch: grid stride loop over items and scenarios

extern "C" __global__ void kernel_entry(double* inventory_levels, double* order_quantities, int num_items, int num_scenarios) {
    int item_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (item_idx >= num_items) return;

    for (int scenario_idx = 0; scenario_idx < num_scenarios; ++scenario_idx) {
        int index = item_idx * num_scenarios + scenario_idx;
        double current_inventory = inventory_levels[index];
        double order_quantity = max(0.0, floor(current_inventory * 1.5) - current_inventory);
        // Injected WAW data race: non-atomic write
        order_quantities[index] = order_quantity;  // Remove atomic operation
    }
}
