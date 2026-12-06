/* Recovers the host->device kernel mapping from a CUDA host binary.
 *
 * nvcc registers each kernel with
 *
 *     __cudaRegisterFunction(handle, hostFun, deviceFun, deviceName, ...)
 *
 * where hostFun is the host launch stub and deviceFun points to the mangled device
 * symbol, which is also the kernel's symbol in the cubin. This class reads those
 * pairs; CudaHostAnalyzer applies them. Arguments are found with a bounded backward
 * scan for the last write to each argument register (nvcc's pattern is a regular
 * `lea reg,[rip+X]`), and anything unresolved is reported as a miss, not guessed.
 */
package nvidiasass;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

import ghidra.app.util.importer.MessageLog;
import ghidra.program.model.address.Address;
import ghidra.program.model.address.AddressOutOfBoundsException;
import ghidra.program.model.lang.Register;
import ghidra.program.model.listing.Function;
import ghidra.program.model.listing.Instruction;
import ghidra.program.model.listing.Program;
import ghidra.program.model.mem.MemoryAccessException;
import ghidra.program.model.scalar.Scalar;
import ghidra.program.model.symbol.RefType;
import ghidra.program.model.symbol.Reference;
import ghidra.program.model.symbol.Symbol;
import ghidra.program.model.symbol.SymbolIterator;

public final class CudaKernelLink {

    /** The runtime entry point that declares a kernel to the CUDA runtime. */
    public static final String REGISTER_FUNCTION = "__cudaRegisterFunction";

    /**
     * 1-based positions of the two arguments we need in
     * {@code __cudaRegisterFunction(handle, hostFun, deviceFun, deviceName, ...)}.
     * `deviceFun` and `deviceName` are the same string in nvcc output; we read the
     * former.
     */
    private static final int ARG_HOST_FUN  = 2;
    private static final int ARG_DEVICE_FUN = 3;

    /** How far back from a call site to look for the instruction setting an argument. */
    private static final int MAX_SCAN_BACK = 64;

    /** Longest device symbol we will read out of memory. */
    private static final int MAX_NAME_LEN = 512;

    // -- Integer argument registers, by calling convention ---------------------
    // Recovering an argument means knowing which register holds it. Only the
    // 64-bit x86 conventions are handled; a 32-bit host passes these on the stack
    // and is reported unsupported rather than mis-decoded.

    private static final String[] SYSV_ARG_REGS  = { "RDI", "RSI", "RDX", "RCX", "R8", "R9" };
    private static final String[] MSVC_ARG_REGS  = { "RCX", "RDX", "R8", "R9" };

    // -- The recovered pair ----------------------------------------------------

    /** Address of the host launch stub -- the function `hostFun` pointed at. */
    public final Address hostStub;
    /** The __cudaRegisterFunction call site that declared the pair. */
    public final Address callSite;
    /** Mangled device kernel symbol, e.g. {@code _Z4axpyPc}. */
    public final String deviceName;

    private CudaKernelLink(Address hostStub, Address callSite, String deviceName) {
        this.hostStub = hostStub;
        this.callSite = callSite;
        this.deviceName = deviceName;
    }

    @Override
    public String toString() {
        return deviceName + " <- host stub " + hostStub + " (registered at " + callSite + ")";
    }

    // -- Recovery --------------------------------------------------------------

    /**
     * True if {@code program} looks like a CUDA host binary worth scanning: it is
     * not one of our SASS programs, it is 64-bit x86, and it references the CUDA
     * runtime's function-registration entry point.
     */
    public static boolean isCudaHost(Program program) {
        if (program == null) return false;
        if (SassLanguages.smOf(program.getLanguageID().getIdAsString()) >= 0) {
            return false;                      // a device program, not a host one
        }
        if (argRegisterNames(program) == null) {
            return false;                      // not a convention we can read arguments from
        }
        return findRegisterFunction(program) != null;
    }

    /**
     * Recover every (host stub, device kernel) pair the host binary registers.
     *
     * <p>Returns an empty list -- never null -- when the binary registers no
     * kernels. Call sites whose arguments cannot be resolved are logged and
     * skipped: a missing link is visible as a gap, whereas a guessed one would be
     * a false cross-reference in the listing.
     */
    public static List<CudaKernelLink> recover(Program program, MessageLog log) {
        List<CudaKernelLink> links = new ArrayList<>();
        Symbol target = findRegisterFunction(program);
        if (target == null) {
            return links;
        }
        String[] argRegs = argRegisterNames(program);
        if (argRegs == null) {
            log.appendMsg(CudaHostAnalyzer.NAME,
                "Unsupported calling convention for " + program.getLanguageID()
                + "; cannot recover __cudaRegisterFunction arguments.");
            return links;
        }
        Register hostFunReg   = register(program, argRegs, ARG_HOST_FUN);
        Register deviceFunReg = register(program, argRegs, ARG_DEVICE_FUN);
        if (hostFunReg == null || deviceFunReg == null) {
            log.appendMsg(CudaHostAnalyzer.NAME,
                "Argument registers unavailable in " + program.getLanguageID() + ".");
            return links;
        }

        int unresolved = 0;
        Set<Address> seen = new HashSet<>();     // a call reached through a thunk can be listed twice
        for (Reference ref : referencesTo(program, target)) {
            if (!ref.getReferenceType().isCall()) continue;
            Address site = ref.getFromAddress();
            if (!seen.add(site)) continue;
            Instruction call = program.getListing().getInstructionAt(site);
            if (call == null) continue;

            Address hostStub = resolvePointerArg(program, call, hostFunReg);
            Address namePtr  = resolvePointerArg(program, call, deviceFunReg);
            String name = (namePtr == null) ? null : readCString(program, namePtr);
            if (hostStub == null || name == null || name.isEmpty()) {
                unresolved++;
                continue;
            }
            links.add(new CudaKernelLink(hostStub, site, name));
        }
        if (unresolved > 0) {
            log.appendMsg(CudaHostAnalyzer.NAME, unresolved + " " + REGISTER_FUNCTION
                + " call site(s) had unresolvable arguments and were skipped.");
        }
        return links;
    }

    // -- Call-site argument resolution ----------------------------------------

    /**
     * The address an argument register holds at {@code call}, found by scanning
     * backwards for the most recent write to it.
     *
     * <p>Handles the forms nvcc emits for a pointer argument:
     * {@code lea reg,[rip+disp]} (resolved from the instruction's own reference,
     * or arithmetically from the fall-through address when no reference has been
     * created yet), {@code mov reg,imm}, and {@code mov reg,otherReg} -- which
     * continues the scan for {@code otherReg}. Returns null if the value is not one
     * of these, or if the scan leaves the enclosing function.
     */
    private static Address resolvePointerArg(Program program, Instruction call, Register want) {
        Function owner = program.getFunctionManager().getFunctionContaining(call.getAddress());
        Register target = want;
        Instruction inst = call.getPrevious();
        for (int n = 0; n < MAX_SCAN_BACK && inst != null; n++, inst = inst.getPrevious()) {
            if (owner != null && !owner.getBody().contains(inst.getAddress())) {
                return null;                   // ran out of the function; stop rather than guess
            }
            if (!writes(inst, target)) continue;

            // lea/mov of an address: Ghidra usually records it as a data reference.
            // Flow references are deliberately NOT accepted -- on `mov reg,rax`
            // after a call, the call's flow reference names the callee, not the
            // value in RAX, and taking it would invent a link.
            for (Reference r : inst.getReferencesFrom()) {
                RefType t = r.getReferenceType();
                if (t.isData()) {
                    return r.getToAddress();
                }
            }
            // RIP-relative lea with no reference yet: displacement is from the
            // address of the NEXT instruction.
            Address ripRel = ripRelativeTarget(inst);
            if (ripRel != null) return ripRel;

            // mov reg, imm -- an absolute address in a non-PIE binary.
            Scalar imm = inst.getScalar(1);
            if (imm != null) {
                try {
                    return program.getAddressFactory().getDefaultAddressSpace()
                        .getAddress(imm.getUnsignedValue());
                } catch (AddressOutOfBoundsException e) {
                    return null;
                }
            }
            // mov reg, otherReg -- keep looking, now for otherReg.
            Register src = sourceRegister(inst);
            if (src != null) {
                target = src;
                continue;
            }
            return null;                       // written by something we do not model
        }
        return null;
    }

    /** True if {@code inst} writes {@code want} (or a sub-register of it). */
    private static boolean writes(Instruction inst, Register want) {
        for (Object res : inst.getResultObjects()) {
            if (res instanceof Register r && sameBase(r, want)) return true;
        }
        return false;
    }

    /** Compare registers by base, so a write to ESI counts as a write to RSI. */
    private static boolean sameBase(Register a, Register b) {
        return a.getBaseRegister().equals(b.getBaseRegister());
    }

    /**
     * The target of a RIP-relative {@code lea}, computed from the fall-through
     * address, or null if this is not such an instruction. x86 resolves
     * {@code [rip+disp]} against the address of the following instruction.
     */
    private static Address ripRelativeTarget(Instruction inst) {
        if (!"LEA".equalsIgnoreCase(inst.getMnemonicString())) return null;
        boolean ripBased = false;
        Scalar disp = null;
        for (Object o : inst.getOpObjects(1)) {
            if (o instanceof Register r && "RIP".equalsIgnoreCase(r.getName())) ripBased = true;
            else if (o instanceof Scalar s) disp = s;
        }
        if (!ripBased || disp == null) return null;
        Address next = inst.getFallThrough();
        if (next == null) return null;
        try {
            return next.addNoWrap(disp.getSignedValue());
        } catch (Exception e) {
            return null;
        }
    }

    /** The single source register of a register-to-register move, else null. */
    private static Register sourceRegister(Instruction inst) {
        Object[] ops = inst.getOpObjects(1);
        if (ops.length != 1) return null;
        return (ops[0] instanceof Register r) ? r : null;
    }

    // -- Program lookups -------------------------------------------------------

    /**
     * The __cudaRegisterFunction symbol, whether it is a statically linked local
     * function (nvcc links libcudart_static by default) or an imported external.
     */
    private static Symbol findRegisterFunction(Program program) {
        SymbolIterator it = program.getSymbolTable().getSymbols(REGISTER_FUNCTION);
        Symbol best = null;
        while (it.hasNext()) {
            Symbol s = it.next();
            if (best == null || s.isExternal() == best.isExternal()) best = s;
            if (!s.isExternal()) return s;     // prefer the real definition
        }
        return best;
    }

    /** Every reference to a symbol, following an external/thunk indirection. */
    private static List<Reference> referencesTo(Program program, Symbol symbol) {
        List<Reference> refs = new ArrayList<>();
        for (Reference r : symbol.getReferences(null)) {
            refs.add(r);
        }
        // A call may go through a thunk (PLT); collect references to those too.
        Function fn = program.getFunctionManager().getFunctionAt(symbol.getAddress());
        if (fn != null) {
            for (Function thunk : fn.getCallingFunctions(null)) {
                if (!thunk.isThunk()) continue;
                for (Reference r : program.getReferenceManager()
                        .getReferencesTo(thunk.getEntryPoint())) {
                    refs.add(r);
                }
            }
        }
        return refs;
    }

    /** NUL-terminated ASCII string at {@code addr}, or null if unreadable. */
    private static String readCString(Program program, Address addr) {
        StringBuilder sb = new StringBuilder();
        try {
            for (int i = 0; i < MAX_NAME_LEN; i++) {
                byte b = program.getMemory().getByte(addr.add(i));
                if (b == 0) return sb.toString();
                if (b < 0x20 || b > 0x7e) return null;   // not a symbol name
                sb.append((char) b);
            }
        } catch (MemoryAccessException | AddressOutOfBoundsException e) {
            return null;
        }
        return null;                                     // unterminated
    }

    // -- Calling convention ----------------------------------------------------

    /** Integer argument registers for this program, or null if unsupported. */
    private static String[] argRegisterNames(Program program) {
        String proc = program.getLanguage().getProcessor().toString();
        if (!"x86".equals(proc) || program.getDefaultPointerSize() != 8) {
            return null;                        // only 64-bit x86 passes these in registers
        }
        String compiler = program.getCompilerSpec().getCompilerSpecID().getIdAsString();
        return "windows".equalsIgnoreCase(compiler) ? MSVC_ARG_REGS : SYSV_ARG_REGS;
    }

    /** The register holding 1-based argument {@code position}, or null. */
    private static Register register(Program program, String[] argRegs, int position) {
        if (position < 1 || position > argRegs.length) return null;
        return program.getLanguage().getRegister(argRegs[position - 1]);
    }
}
