/* Applies a kernel parameter layout (CudaKernelParams) to a device program:
 *
 *   - a label on each parameter slot in `.nv.constant0.<kernel>` (param_0, ...);
 *   - a read reference from every instruction whose c[0x0][...] operand falls in a
 *     slot, plus an EOL comment naming the parameter;
 *   - a PRE comment at the kernel entry with the parameter table (the plate belongs
 *     to CudaHostAnalyzer).
 *
 * Idempotent: it runs once untyped at import and again with types from the host.
 */
package nvidiasass;

import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import ghidra.program.model.address.Address;
import ghidra.program.model.listing.CommentType;
import ghidra.program.model.listing.Instruction;
import ghidra.program.model.listing.Program;
import ghidra.program.model.mem.MemoryBlock;
import ghidra.program.model.scalar.Scalar;
import ghidra.program.model.symbol.RefType;
import ghidra.program.model.symbol.Reference;
import ghidra.program.model.symbol.SourceType;

public final class CudaParamAnnotator {

    /**
     * A constant-bank-0 operand as our SLEIGH renders it -- the same form nvdisasm
     * prints. Only bank 0 carries kernel parameters, so the bank is matched
     * literally rather than captured.
     */
    private static final Pattern CBANK0 = Pattern.compile("c\\[0x0\\]\\[0x([0-9a-fA-F]+)\\]");

    private CudaParamAnnotator() {}

    /** What one call actually annotated, for logging. */
    public static final class Result {
        public final int labelled;
        public final int referenced;
        Result(int labelled, int referenced) {
            this.labelled = labelled;
            this.referenced = referenced;
        }
    }

    /**
     * Annotate one kernel's parameters.
     *
     * @param types declared parameter types in ordinal order, from the host stub's
     *              demangled signature; null when no host program is loaded, and
     *              ignored if its length does not match the parameter count (an
     *              {@code extern "C"} kernel, or a signature we mis-split, must not
     *              silently shift every type by one).
     * @return what was annotated, or null if the kernel has no recoverable layout.
     */
    public static Result apply(Program device, String kernel, Address entry,
            CudaKernelParams params, List<String> types) {
        if (params == null || params.params.isEmpty()) return null;

        if (types != null && types.size() == params.params.size()) {
            for (int i = 0; i < types.size(); i++) {
                params.params.get(i).type = types.get(i);
            }
        }

        MemoryBlock constants = device.getMemory().getBlock(
            CudaKernelParams.CONSTANT0_PREFIX + kernel);
        int labelled = labelSlots(device, kernel, params, constants);
        int referenced = annotateUses(device, kernel, params, constants);

        if (entry != null) {
            device.getListing().setComment(entry, CommentType.PRE, table(kernel, params));
        }
        return new Result(labelled, referenced);
    }

    /** The parameter table, as it appears above the kernel entry. */
    private static String table(String kernel, CudaKernelParams params) {
        StringBuilder sb = new StringBuilder();
        sb.append("kernel parameters of ").append(kernel)
          .append("  (constant bank 0, base 0x").append(Integer.toHexString(params.base))
          .append(", ").append(params.windowSize).append(" bytes)\n");
        for (CudaKernelParams.Param p : params.params) {
            sb.append(String.format("  c[0x0][0x%x]  param_%d  %-8s %s%n",
                params.base + p.offset, p.ordinal, p.sizeText(),
                p.type == null ? "" : p.type));
        }
        return sb.toString().stripTrailing();
    }

    /** Name each parameter's slot inside the kernel's constant-bank-0 section. */
    private static int labelSlots(Program device, String kernel, CudaKernelParams params,
            MemoryBlock constants) {
        if (constants == null) return 0;
        int n = 0;
        for (CudaKernelParams.Param p : params.params) {
            Address slot = slotAddress(constants, params, p);
            if (slot == null) continue;
            try {
                device.getSymbolTable().createLabel(slot, p.labelFor(kernel), SourceType.ANALYSIS);
                device.getListing().setComment(slot, CommentType.EOL, p.describe());
                n++;
            } catch (Exception e) {
                // Slot outside the block, or a name clash -- the entry table still lists it.
            }
        }
        return n;
    }

    /**
     * Comment and cross-reference every instruction in the kernel's text block that
     * reads a parameter slot. Offsets below the parameter window (the stack pointer,
     * grid constants) are left alone.
     */
    private static int annotateUses(Program device, String kernel, CudaKernelParams params,
            MemoryBlock constants) {
        MemoryBlock text = device.getMemory().getBlock(".text." + kernel);
        if (text == null) return 0;
        int n = 0;
        for (Instruction inst : device.getListing().getInstructions(
                new ghidra.program.model.address.AddressSet(text.getStart(), text.getEnd()), true)) {
            String text0 = inst.toString();
            Matcher m = CBANK0.matcher(text0);
            while (m.find()) {
                long offset = Long.parseLong(m.group(1), 16);
                List<CudaKernelParams.Param> hit =
                    params.covering(offset, accessWidth(inst.getMnemonicString()));
                if (hit.isEmpty()) continue;

                StringBuilder note = new StringBuilder("reads ");
                for (int i = 0; i < hit.size(); i++) {
                    if (i > 0) note.append(", ");
                    note.append(hit.get(i).describe());
                }
                device.getListing().setComment(inst.getAddress(), CommentType.EOL, note.toString());
                for (CudaKernelParams.Param p : hit) {
                    Address slot = slotAddress(constants, params, p);
                    if (slot != null) {
                        device.getReferenceManager().addMemoryReference(inst.getAddress(), slot,
                            RefType.READ, SourceType.ANALYSIS, operandOf(inst, offset));
                    }
                }
                n++;
            }
        }
        return n;
    }

    /**
     * Bytes a constant-bank read touches, from the SASS width suffix on the
     * mnemonic ({@code LDC.64}, {@code LDCU.128}, {@code LDC.U8} ...). Defaults to
     * 4, the unsuffixed width -- deliberately the narrowest plausible reading, so
     * an unrecognised suffix under-reports rather than claiming a parameter the
     * instruction may not touch.
     */
    static int accessWidth(String mnemonic) {
        String m = mnemonic.toUpperCase();
        if (m.contains(".128")) return 16;
        if (m.contains(".64")) return 8;
        if (m.contains(".U16") || m.contains(".S16")) return 2;
        if (m.contains(".U8") || m.contains(".S8")) return 1;
        return 4;
    }

    /**
     * Address of a parameter's slot. `.nv.constant0.<kernel>` is constant bank 0
     * from offset 0, so the slot sits at blockStart + base + parameter offset.
     */
    private static Address slotAddress(MemoryBlock constants, CudaKernelParams params,
            CudaKernelParams.Param p) {
        if (constants == null) return null;
        try {
            Address a = constants.getStart().addNoWrap((long) params.base + p.offset);
            return constants.contains(a) ? a : null;
        } catch (Exception e) {
            return null;
        }
    }

    /**
     * Index of the operand carrying {@code offset}, so the reference hangs off the
     * constant-bank operand rather than the whole instruction. Falls back to the
     * mnemonic when no operand scalar matches.
     */
    private static int operandOf(Instruction inst, long offset) {
        for (int i = 0; i < inst.getNumOperands(); i++) {
            for (Object o : inst.getOpObjects(i)) {
                if (o instanceof Scalar s && s.getUnsignedValue() == offset) return i;
            }
        }
        return Reference.MNEMONIC;
    }
}
