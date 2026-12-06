/* Host <-> device cross-referencing for CUDA binaries.
 *
 * Runs on the host program. It recovers (host stub -> device kernel) pairs from
 * __cudaRegisterFunction (see CudaKernelLink) and annotates both sides:
 *
 *   host program    names each launch stub after its kernel, adds a plate comment,
 *                   and an external reference to the kernel in the device program
 *   device program  a plate comment on each kernel naming its host stub, and the
 *                   parameter slots labelled with the types from the stub's
 *                   demangled signature (CudaParamAnnotator)
 *
 * Every annotated address also gets a "CUDA" bookmark. Device programs are found by
 * language in the project; if there are none, only the host side is annotated.
 */
package nvidiasass;

import java.util.ArrayList;
import java.util.List;

import ghidra.app.cmd.function.CreateFunctionCmd;
import ghidra.app.services.AbstractAnalyzer;
import ghidra.app.services.AnalysisPriority;
import ghidra.app.services.AnalyzerType;
import ghidra.app.util.demangler.DemangledFunction;
import ghidra.app.util.demangler.DemangledObject;
import ghidra.app.util.demangler.DemangledParameter;
import ghidra.app.util.demangler.DemanglerUtil;
import ghidra.app.util.importer.MessageLog;
import ghidra.framework.main.AppInfo;
import ghidra.framework.model.DomainFile;
import ghidra.framework.model.DomainFolder;
import ghidra.framework.model.DomainObject;
import ghidra.framework.model.Project;
import ghidra.program.model.address.Address;
import ghidra.program.model.address.AddressSetView;
import ghidra.program.model.listing.BookmarkManager;
import ghidra.program.model.listing.CommentType;
import ghidra.program.model.listing.Function;
import ghidra.program.model.listing.Program;
import ghidra.program.model.symbol.RefType;
import ghidra.program.model.symbol.SourceType;
import ghidra.program.model.symbol.Symbol;
import ghidra.program.model.symbol.SymbolIterator;
import ghidra.util.exception.CancelledException;
import ghidra.util.task.TaskMonitor;

public class CudaHostAnalyzer extends AbstractAnalyzer {

    public static final String NAME = "CUDA Host-Device Cross-Reference";
    private static final String DESCRIPTION =
        "Recovers the host-stub -> device-kernel mapping from __cudaRegisterFunction and "
        + "cross-references it against the SASS programs loaded from the same container.";

    /** Bookmark category for every address this analyzer touches. */
    private static final String BOOKMARK_CATEGORY = "CUDA";

    /** How deep below the project root to look for device programs. */
    private static final int MAX_FOLDER_DEPTH = 4;

    public CudaHostAnalyzer() {
        super(NAME, DESCRIPTION, AnalyzerType.BYTE_ANALYZER);
        // Runs after functions have been found: the registration call sites must be
        // disassembled before their arguments can be read back.
        setPriority(AnalysisPriority.LOW_PRIORITY);
        setDefaultEnablement(true);
        setSupportsOneTimeAnalysis();
    }

    @Override
    public boolean canAnalyze(Program program) {
        return CudaKernelLink.isCudaHost(program);
    }

    @Override
    public boolean added(Program program, AddressSetView set, TaskMonitor monitor, MessageLog log)
            throws CancelledException {
        List<CudaKernelLink> links = CudaKernelLink.recover(program, log);
        if (links.isEmpty()) {
            log.appendMsg(NAME, "No CUDA kernel registrations found.");
            return false;
        }
        log.appendMsg(NAME, "Recovered " + links.size() + " host-device kernel link(s).");

        List<DomainFile> deviceFiles = findDeviceProgramFiles(program, log);
        for (CudaKernelLink link : links) {
            monitor.checkCancelled();
            annotateHost(program, link, deviceFiles.isEmpty() ? null : deviceFiles, log);
        }
        for (DomainFile df : deviceFiles) {
            monitor.checkCancelled();
            annotateDevice(program, df, links, monitor, log);
        }
        if (deviceFiles.isEmpty()) {
            log.appendMsg(NAME, "No NVIDIA_SASS device program found alongside this one; "
                + "host side annotated, device side skipped.");
        }
        return true;
    }

    // -- Host-side annotation --------------------------------------------------

    /**
     * Name the launch stub, describe it, and point the registration call site at
     * the device kernel. Every step is individually guarded: a stub that already
     * has a user-supplied name keeps it, and a failure to place one annotation
     * never stops the rest.
     */
    private void annotateHost(Program program, CudaKernelLink link, List<DomainFile> deviceFiles,
            MessageLog log) {
        String demangled = demangle(program, link.deviceName);

        // A function at the stub: nvcc's stub is reachable only through the
        // registration pointer, so nothing else necessarily creates one.
        Function stub = program.getFunctionManager().getFunctionAt(link.hostStub);
        if (stub == null) {
            new CreateFunctionCmd(link.hostStub).applyTo(program, TaskMonitor.DUMMY);
            stub = program.getFunctionManager().getFunctionAt(link.hostStub);
        }
        if (stub != null && stub.getSymbol().getSource() == SourceType.DEFAULT) {
            try {
                stub.setName("cudaLaunchStub_" + link.deviceName, SourceType.ANALYSIS);
            } catch (Exception e) {
                // Name clash or invalid characters -- the plate comment still identifies it.
            }
        }

        StringBuilder plate = new StringBuilder();
        plate.append("CUDA kernel launch stub\n");
        plate.append("device kernel: ").append(link.deviceName).append('\n');
        if (demangled != null) {
            plate.append("               ").append(demangled).append('\n');
        }
        plate.append("registered at: ").append(link.callSite).append('\n');
        plate.append("device image:  ")
             .append(deviceFiles == null ? "not loaded in this project"
                                         : describe(deviceFiles));
        setPlate(program, link.hostStub, plate.toString());
        bookmark(program, link.hostStub, "launch stub for " + link.deviceName);

        program.getListing().setComment(link.callSite, CommentType.EOL,
            "registers " + link.hostStub + " as device kernel " + link.deviceName);
        bookmark(program, link.callSite, "registers device kernel " + link.deviceName);
    }

    /**
     * Add an external reference from the registration call site to the kernel's
     * entry in {@code deviceFile}, making the device program navigable from the
     * host listing. Ghidra resolves the reference through the external program
     * association set here.
     */
    private void linkToDeviceProgram(Program program, CudaKernelLink link, DomainFile deviceFile,
            Address deviceEntry, MessageLog log) {
        String libraryName = deviceFile.getName();
        try {
            program.getExternalManager().setExternalPath(libraryName, deviceFile.getPathname(), true);
            program.getReferenceManager().addExternalReference(link.callSite, libraryName,
                link.deviceName, deviceEntry, SourceType.ANALYSIS, 0, RefType.DATA);
        } catch (Exception e) {
            log.appendMsg(NAME, "Could not link " + link.deviceName + " to " + libraryName
                + ": " + e.getMessage());
        }
    }

    // -- Device-side annotation ------------------------------------------------

    /**
     * Open a device program and, for every link whose kernel symbol it defines,
     * record on the kernel entry which host stub launches it -- and complete the
     * host-side external reference now that the entry address is known.
     *
     * <p>The device program is opened as a separate domain object with its own
     * transaction, and saved and released afterwards. Any failure (the file is
     * read-only, or held by another tool) is logged and skipped rather than
     * failing the host analysis.
     */
    private void annotateDevice(Program hostProgram, DomainFile deviceFile,
            List<CudaKernelLink> links, TaskMonitor monitor, MessageLog log) {
        DomainObject obj = null;
        Program device = null;
        int txId = -1;
        boolean changed = false;
        try {
            obj = deviceFile.getDomainObject(this, false, false, monitor);
            if (!(obj instanceof Program p)) return;
            device = p;
            txId = device.startTransaction(NAME);

            for (CudaKernelLink link : links) {
                Address entry = kernelEntry(device, link.deviceName);
                if (entry == null) continue;

                String hostName = hostSymbolName(hostProgram, link.hostStub);
                String plate = "CUDA device kernel: " + link.deviceName + "\n"
                    + "launched from host stub " + hostName + " at " + link.hostStub + "\n"
                    + "in host program " + hostProgram.getDomainFile().getPathname();
                setPlate(device, entry, plate);
                bookmark(device, entry, "launched from host " + hostName
                    + " (" + hostProgram.getName() + ":" + link.hostStub + ")");
                changed = true;

                // The argument-level half of the link: the device side knows where
                // each parameter sits in constant bank 0, and the host side knows
                // what each one is declared as. Re-applying the annotation here (the
                // device analyzer already did it typeless) joins the two.
                CudaKernelParams params = CudaKernelParams.forKernel(device, link.deviceName);
                if (params != null) {
                    CudaParamAnnotator.apply(device, link.deviceName, entry, params,
                        parameterTypes(hostProgram, link.deviceName));
                }

                // The host->device reference needs the entry address, so it is made
                // here rather than in annotateHost.
                linkToDeviceProgram(hostProgram, link, deviceFile, entry, log);
            }
        } catch (Exception e) {
            log.appendMsg(NAME, "Could not annotate device program "
                + deviceFile.getName() + ": " + e.getMessage());
        } finally {
            if (device != null && txId >= 0) {
                device.endTransaction(txId, changed);
                if (changed) {
                    try {
                        device.save("CUDA host-device cross-reference", monitor);
                    } catch (Exception e) {
                        log.appendMsg(NAME, "Could not save " + deviceFile.getName()
                            + ": " + e.getMessage() + " (annotations remain unsaved)");
                    }
                }
            }
            if (obj != null) obj.release(this);
        }
    }

    /** Entry address of the kernel symbol {@code name} in a device program. */
    private static Address kernelEntry(Program device, String name) {
        SymbolIterator it = device.getSymbolTable().getSymbols(name);
        while (it.hasNext()) {
            Symbol s = it.next();
            if (!s.isExternal()) return s.getAddress();
        }
        return null;
    }

    /** Best available name for the host stub: its symbol, else its address. */
    private static String hostSymbolName(Program program, Address addr) {
        Symbol s = program.getSymbolTable().getPrimarySymbol(addr);
        return s != null ? s.getName() : addr.toString();
    }

    // -- Finding the device programs -------------------------------------------

    /**
     * Project files that use one of our SASS languages, judged from project metadata
     * so nothing is opened needlessly. The search starts at the project root: cubins
     * live in their own folder, and during an import the host has no folder yet.
     */
    private List<DomainFile> findDeviceProgramFiles(Program program, MessageLog log) {
        List<DomainFile> found = new ArrayList<>();
        DomainFile hostFile = program.getDomainFile();
        DomainFolder root = projectRoot(hostFile);
        if (root == null) {
            log.appendMsg(NAME, "No project to search for device programs.");
            return found;
        }
        collectDeviceFiles(root, hostFile, found, 0);
        if (!found.isEmpty()) {
            log.appendMsg(NAME, "Device program(s): " + describe(found));
        }
        return found;
    }

    /**
     * The project's root folder, via the host program's own project data when it
     * has been filed, else via the active project (the case during an import).
     */
    private static DomainFolder projectRoot(DomainFile hostFile) {
        if (hostFile != null && hostFile.getParent() != null) {
            return hostFile.getParent().getProjectData().getRootFolder();
        }
        Project project = AppInfo.getActiveProject();
        return project == null ? null : project.getProjectData().getRootFolder();
    }

    private void collectDeviceFiles(DomainFolder folder, DomainFile hostFile,
            List<DomainFile> out, int depth) {
        if (depth > MAX_FOLDER_DEPTH) return;
        for (DomainFile df : folder.getFiles()) {
            if (df.equals(hostFile)) continue;
            if (!Program.class.isAssignableFrom(df.getDomainObjectClass())) continue;
            if (isSassProgram(df)) out.add(df);
        }
        for (DomainFolder sub : folder.getFolders()) {
            collectDeviceFiles(sub, hostFile, out, depth + 1);
        }
    }

    /** True if the project metadata says this file is one of our SASS programs. */
    private static boolean isSassProgram(DomainFile df) {
        try {
            for (String value : df.getMetadata().values()) {
                if (value != null && value.startsWith(SassLanguages.PROCESSOR + ":")) return true;
            }
        } catch (Exception e) {
            // Metadata unavailable (never-opened or corrupt file) -- treat as not ours.
        }
        return false;
    }

    private static String describe(List<DomainFile> files) {
        StringBuilder sb = new StringBuilder();
        for (DomainFile df : files) {
            if (sb.length() > 0) sb.append(", ");
            sb.append(df.getName());
        }
        return sb.toString();
    }

    // -- Annotation helpers ----------------------------------------------------

    private static void setPlate(Program program, Address addr, String text) {
        program.getListing().setComment(addr, CommentType.PLATE, text);
    }

    private static void bookmark(Program program, Address addr, String note) {
        BookmarkManager bm = program.getBookmarkManager();
        bm.setBookmark(addr, ghidra.program.model.listing.BookmarkType.ANALYSIS,
            BOOKMARK_CATEGORY, note);
    }

    /**
     * Declared parameter types of a kernel, in ordinal order, from its demangled
     * symbol -- the host stub takes the kernel's arguments in the same order, so
     * the mangled name alone carries the argument mapping and the host-side
     * {@code void*[]} argument array never has to be traced.
     *
     * <p>Null when the symbol does not demangle to a function, which is the normal
     * case for an {@code extern "C"} kernel: its name records no signature, so the
     * parameters stay typeless rather than being guessed.
     */
    private static List<String> parameterTypes(Program program, String mangled) {
        try {
            List<DemangledObject> objs = DemanglerUtil.demangle(program, mangled, null);
            for (DemangledObject o : objs) {
                if (!(o instanceof DemangledFunction fn)) continue;
                List<String> types = new ArrayList<>();
                for (DemangledParameter p : fn.getParameters()) {
                    types.add(p.getType().getSignature());
                }
                return types;
            }
        } catch (Exception e) {
            // Not demangleable -- fall through to no type information.
        }
        return null;
    }

    /** Demangled form of a device symbol, or null if it does not demangle. */
    private static String demangle(Program program, String mangled) {
        try {
            List<DemangledObject> d = DemanglerUtil.demangle(program, mangled, null);
            return (d == null || d.isEmpty()) ? null : d.get(0).getSignature(false);
        } catch (Exception e) {
            return null;
        }
    }
}
