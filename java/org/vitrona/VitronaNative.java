package org.vitrona;

/**
 * JNI bridge to the Vitrona native renderer.
 *
 * <p>Typical usage (offscreen rendering, e.g. for embedding in a Java game or mod):
 *
 * <pre>{@code
 * try (VitronaNative renderer = VitronaNative.createOffscreen(1280, 720)) {
 *     renderer.beginFrame(params);          // 30 floats, see FRAME_PARAM_FLOATS
 *     renderer.drawMesh(VitronaNative.MESH_CUBE, modelMatrix, 1, 1, 1, 1,
 *                       VitronaNative.TEXTURE_WHITE, false, 1.0f, 1.0f);
 *     renderer.guiRect(20, 20, 220, 60, 0.05f, 0.06f, 0.1f, 0.8f);
 *     renderer.guiText(30, 30, "Hello from Java", 22, 1, 1, 1, 1);
 *     int outcome = renderer.endFrame();
 *     renderer.copyPixels(rgbaBuffer);      // width * height * 4 bytes (RGBA8, sRGB)
 * }
 * }</pre>
 *
 * <p>All calls are serialized by a native mutex. Instances are not meant to be shared between
 * threads without external synchronization, and a handle must not be used after {@link #close()}.
 */
public final class VitronaNative implements AutoCloseable {
    static {
        System.loadLibrary("vitrona_jni");
    }

    // Built-in mesh ids.
    public static final int MESH_CUBE = 0;
    public static final int MESH_PLANE = 1;
    public static final int MESH_SPHERE = 2;

    // Built-in texture ids.
    public static final int TEXTURE_WHITE = 0;
    public static final int TEXTURE_FONT_ATLAS = 1;

    // Texture creation options.
    public static final int FILTER_LINEAR = 0;
    public static final int FILTER_NEAREST = 1;

    public static final int WRAP_CLAMP_TO_EDGE = 0;
    public static final int WRAP_REPEAT = 1;
    public static final int WRAP_MIRRORED_REPEAT = 2;

    public static final int FORMAT_RGBA8_SRGB = 0;
    public static final int FORMAT_RGBA8_UNORM = 1;
    public static final int FORMAT_R8_UNORM = 2;

    // Outcomes returned by endFrame().
    public static final int OUTCOME_OFFSCREEN = 0;
    public static final int OUTCOME_PRESENTED = 1;
    public static final int OUTCOME_OUT_OF_DATE = 2;
    public static final int OUTCOME_SKIPPED = 3;

    /** Number of floats expected by {@link #beginFrame(float[])}. */
    public static final int FRAME_PARAM_FLOATS = 30;

    /*
     * Frame parameter layout (all colours are linear RGBA/RGB, camera FOV is in degrees):
     *   0..3   clear colour (r, g, b, a)
     *   4..6   camera eye (x, y, z)
     *   7..9   camera target (x, y, z)
     *   10..12 camera up (x, y, z), zero means +Y
     *   13     vertical field of view in degrees
     *   14     near plane
     *   15     far plane
     *   16..18 sun direction (towards the sun)
     *   19     sun intensity
     *   20..22 sun colour (r, g, b)
     *   23..25 ambient colour (r, g, b)
     *   26     fog density (0 disables fog)
     *   27..29 fog colour (r, g, b)
     */

    private long handle;

    private VitronaNative(long handle) {
        this.handle = handle;
    }

    /** Creates an offscreen renderer with validation enabled when available. */
    public static VitronaNative createOffscreen(int width, int height) {
        return createOffscreen(width, height, true);
    }

    public static VitronaNative createOffscreen(int width, int height, boolean validation) {
        long h = nativeCreateOffscreen(width, height, validation);
        if (h == 0) {
            throw new IllegalStateException("Failed to create Vitrona offscreen renderer");
        }
        return new VitronaNative(h);
    }

    private long requireOpen() {
        if (handle == 0) {
            throw new IllegalStateException("VitronaNative is closed");
        }
        return handle;
    }

    /** Human readable device/format information. */
    public String info() {
        return nativeInfo(requireOpen());
    }

    public int width() {
        return nativeWidth(requireOpen());
    }

    public int height() {
        return nativeHeight(requireOpen());
    }

    /** Resizes the offscreen target. The next {@link #endFrame()} uses the new size. */
    public void resize(int width, int height) {
        nativeResize(requireOpen(), width, height);
    }

    /** Begins a frame; see {@link #FRAME_PARAM_FLOATS} for the array layout. */
    public void beginFrame(float[] params) {
        if (params == null || params.length < FRAME_PARAM_FLOATS) {
            throw new IllegalArgumentException("beginFrame expects at least " + FRAME_PARAM_FLOATS + " floats");
        }
        nativeBeginFrame(requireOpen(), params);
    }

    /** Queues a 3D mesh draw. {@code model} is a column-major 4x4 matrix (16 floats). */
    public void drawMesh(int meshId, float[] model, float r, float g, float b, float a,
                         int textureId, boolean unlit, float emissive, float uvScale) {
        if (model == null || model.length != 16) {
            throw new IllegalArgumentException("model must be a 16-float column-major matrix");
        }
        nativeDrawMesh(requireOpen(), meshId, model, r, g, b, a, textureId, unlit, emissive, uvScale);
    }

    /** Untextured, lit convenience overload. */
    public void drawMesh(int meshId, float[] model) {
        drawMesh(meshId, model, 1, 1, 1, 1, TEXTURE_WHITE, false, 1.0f, 1.0f);
    }

    /**
     * Uploads a mesh. {@code vertices} contains 12 floats per vertex:
     * position(3), normal(3), uv(2), color(4). Returns a new mesh id (>= 3).
     */
    public int createMesh(float[] vertices, int[] indices) {
        return nativeCreateMesh(requireOpen(), vertices, indices);
    }

    public void destroyMesh(int meshId) {
        nativeDestroyMesh(requireOpen(), meshId);
    }

    /** Creates an RGBA8 sRGB texture with linear filtering and clamp-to-edge wrapping. */
    public int createTexture(byte[] rgba, int width, int height) {
        return createTexture(rgba, width, height, FILTER_LINEAR, WRAP_CLAMP_TO_EDGE, FORMAT_RGBA8_SRGB);
    }

    public int createTexture(byte[] pixels, int width, int height, int filter, int wrap, int format) {
        return nativeCreateTexture(requireOpen(), pixels, width, height, filter, wrap, format);
    }

    public void destroyTexture(int textureId) {
        nativeDestroyTexture(requireOpen(), textureId);
    }

    /** Queues a solid-colour GUI rectangle in pixel coordinates (origin top-left). Colours are sRGB. */
    public void guiRect(float x, float y, float w, float h, float r, float g, float b, float a) {
        nativeGuiRect(requireOpen(), x, y, w, h, r, g, b, a);
    }

    /** Draws an entire texture as a GUI image. */
    public void guiImage(int textureId, float x, float y, float w, float h,
                         float r, float g, float b, float a) {
        guiImageRegion(textureId, x, y, w, h, 0, 0, 1, 1, r, g, b, a);
    }

    /** Draws a sub-region of a texture (uv in [0,1], v=0 at the top). */
    public void guiImageRegion(int textureId, float x, float y, float w, float h,
                               float u0, float v0, float u1, float v1,
                               float r, float g, float b, float a) {
        nativeGuiImage(requireOpen(), textureId, x, y, w, h, u0, v0, u1, v1, r, g, b, a);
    }

    /** Queues anti-aliased text using the bundled monospace font. Returns the text width in pixels. */
    public float guiText(float x, float y, String text, float size, float r, float g, float b, float a) {
        if (text == null) {
            throw new IllegalArgumentException("text must not be null");
        }
        return nativeGuiText(requireOpen(), x, y, text, size, r, g, b, a);
    }

    public float measureText(String text, float size) {
        if (text == null) {
            throw new IllegalArgumentException("text must not be null");
        }
        return nativeMeasureText(requireOpen(), text, size);
    }

    /** Submits the frame. Returns one of the {@code OUTCOME_*} constants. */
    public int endFrame() {
        return nativeEndFrame(requireOpen());
    }

    /**
     * Copies the latest offscreen RGBA8 frame into {@code dst} and returns the number of bytes
     * written (width * height * 4). Throws if {@code dst} is too small or no frame was rendered.
     */
    public int copyPixels(byte[] dst) {
        if (dst == null) {
            throw new IllegalArgumentException("dst must not be null");
        }
        return nativeCopyPixels(requireOpen(), dst);
    }

    /** Allocates and returns a fresh RGBA8 byte array for the latest offscreen frame. */
    public byte[] pixels() {
        return nativePixels(requireOpen());
    }

    @Override
    public void close() {
        if (handle != 0) {
            long h = handle;
            handle = 0;
            nativeDestroy(h);
        }
    }

    // -----------------------------------------------------------------------------------------
    // Native methods (implemented in vitrona-jni/src/lib.rs)
    // -----------------------------------------------------------------------------------------

    private static native long nativeCreateOffscreen(int width, int height, boolean validation);
    private static native void nativeDestroy(long handle);
    private static native void nativeResize(long handle, int width, int height);
    private static native String nativeInfo(long handle);
    private static native int nativeWidth(long handle);
    private static native int nativeHeight(long handle);
    private static native void nativeBeginFrame(long handle, float[] params);
    private static native void nativeDrawMesh(long handle, int meshId, float[] model,
                                              float r, float g, float b, float a,
                                              int textureId, boolean unlit, float emissive, float uvScale);
    private static native int nativeCreateMesh(long handle, float[] vertices, int[] indices);
    private static native void nativeDestroyMesh(long handle, int meshId);
    private static native int nativeCreateTexture(long handle, byte[] pixels, int width, int height,
                                                  int filter, int wrap, int format);
    private static native void nativeDestroyTexture(long handle, int textureId);
    private static native void nativeGuiRect(long handle, float x, float y, float w, float h,
                                             float r, float g, float b, float a);
    private static native void nativeGuiImage(long handle, int textureId, float x, float y, float w, float h,
                                              float u0, float v0, float u1, float v1,
                                              float r, float g, float b, float a);
    private static native float nativeGuiText(long handle, float x, float y, String text, float size,
                                              float r, float g, float b, float a);
    private static native float nativeMeasureText(long handle, String text, float size);
    private static native int nativeEndFrame(long handle);
    private static native int nativeCopyPixels(long handle, byte[] dst);
    private static native byte[] nativePixels(long handle);
}
