package org.vitrona;

import java.awt.image.BufferedImage;
import java.io.File;
import java.util.ArrayList;
import java.util.List;
import javax.imageio.ImageIO;

/**
 * Standalone demo / smoke test for the Vitrona JNI bridge. It renders a small 3D + 2D scene
 * offscreen, copies the RGBA frame into Java and writes it as a PNG.
 *
 * <p>Build and run from the repository root:
 *
 * <pre>
 * cargo build -p vitrona-jni
 * javac -d java/build java/org/vitrona/*.java
 * java -Djava.library.path=target/debug -cp java/build org.vitrona.JniDemo jni_demo.png
 * </pre>
 */
public final class JniDemo {
    public static void main(String[] args) throws Exception {
        System.setProperty("java.awt.headless", "true");

        String output = args.length > 0 ? args[0] : "jni_demo.png";
        int width = args.length > 1 ? Integer.parseInt(args[1]) : 960;
        int height = args.length > 2 ? Integer.parseInt(args[2]) : 540;

        try (VitronaNative renderer = VitronaNative.createOffscreen(width, height, false)) {
            System.out.println("JNI renderer: " + renderer.info());

            // ---- procedural checker texture (RGBA8, sRGB) -----------------------------------
            final int texSize = 16;
            byte[] texPixels = new byte[texSize * texSize * 4];
            for (int y = 0; y < texSize; y++) {
                for (int x = 0; x < texSize; x++) {
                    int i = (y * texSize + x) * 4;
                    boolean even = ((x / 4) + (y / 4)) % 2 == 0;
                    boolean edge = x < 1 || y < 1;
                    if (edge) {
                        texPixels[i] = (byte) 210;
                        texPixels[i + 1] = (byte) 150;
                        texPixels[i + 2] = (byte) 70;
                    } else if (even) {
                        texPixels[i] = (byte) 44;
                        texPixels[i + 1] = (byte) 92;
                        texPixels[i + 2] = (byte) 132;
                    } else {
                        texPixels[i] = (byte) 30;
                        texPixels[i + 1] = (byte) 58;
                        texPixels[i + 2] = (byte) 92;
                    }
                    texPixels[i + 3] = (byte) 255;
                }
            }
            int checker = renderer.createTexture(texPixels, texSize, texSize,
                    VitronaNative.FILTER_NEAREST, VitronaNative.WRAP_REPEAT, VitronaNative.FORMAT_RGBA8_SRGB);

            // ---- custom pyramid mesh uploaded from Java --------------------------------------
            float[] pyramidVertices = buildPyramid();
            int[] pyramidIndices = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17 };
            int pyramid = renderer.createMesh(pyramidVertices, pyramidIndices);

            // ---- frame parameters -------------------------------------------------------------
            float[] params = new float[VitronaNative.FRAME_PARAM_FLOATS];
            // Clear: display sRGB (0.07, 0.11, 0.22) converted to linear.
            params[0] = srgb(0.07);
            params[1] = srgb(0.11);
            params[2] = srgb(0.22);
            params[3] = 1.0f;
            // Camera.
            params[4] = 3.6f;
            params[5] = 2.7f;
            params[6] = 4.8f;
            params[7] = 0.0f;
            params[8] = 0.75f;
            params[9] = 0.0f;
            params[10] = 0.0f;
            params[11] = 1.0f;
            params[12] = 0.0f;
            params[13] = 52.0f; // fov degrees
            params[14] = 0.1f;
            params[15] = 200.0f;
            // Sun.
            params[16] = 0.5f;
            params[17] = 0.9f;
            params[18] = 0.4f;
            params[19] = 1.15f;
            params[20] = 1.0f;
            params[21] = 0.93f;
            params[22] = 0.82f;
            // Ambient.
            params[23] = 0.26f;
            params[24] = 0.29f;
            params[25] = 0.36f;
            // Fog: soft horizon blend matching the clear colour.
            params[26] = 0.012f;
            params[27] = params[0];
            params[28] = params[1];
            params[29] = params[2];

            float time = 0.8f;
            renderer.beginFrame(params);

            // Ground plane with tiled checker texture.
            float[] ground = multiply(translation(0, -0.5f, 0), scale(18, 1, 18));
            renderer.drawMesh(VitronaNative.MESH_PLANE, ground, 0.9f, 0.95f, 1.0f, 1.0f,
                    checker, false, 1.0f, 9.0f);

            // Rotating cube.
            float[] cube = multiply(translation(-1.5f, 0.3f, 0.1f),
                    multiply(rotY(time * 0.7f + 0.6f), scale(1.1f, 1.1f, 1.1f)));
            renderer.drawMesh(VitronaNative.MESH_CUBE, cube, 0.55f, 0.78f, 1.0f, 1.0f,
                    VitronaNative.TEXTURE_WHITE, false, 1.0f, 1.0f);

            // Glossy orange sphere.
            float[] sphere = multiply(translation(1.45f, 0.25f, 0.5f), scale(1.0f, 1.0f, 1.0f));
            renderer.drawMesh(VitronaNative.MESH_SPHERE, sphere, 1.0f, 0.5f, 0.22f, 1.0f,
                    VitronaNative.TEXTURE_WHITE, false, 1.0f, 1.0f);

            // Custom pyramid mesh, glowing teal unlit material.
            float[] pyramidModel = multiply(translation(0.35f, 0.55f, -1.45f),
                    multiply(rotY(time), scale(0.95f, 0.95f, 0.95f)));
            renderer.drawMesh(pyramid, pyramidModel, 0.16f, 0.82f, 0.68f, 1.0f,
                    VitronaNative.TEXTURE_WHITE, true, 1.0f, 1.0f);

            // ---- 2D overlay -------------------------------------------------------------------
            float w = width;
            float h = height;
            renderer.guiRect(18, 18, 368, 112, 0.04f, 0.05f, 0.09f, 0.80f);
            renderer.guiRect(18, 18, 368, 4, 0.36f, 0.88f, 0.96f, 1.0f);
            renderer.guiText(32, 30, "VITRONA // JNI BRIDGE", 22, 0.97f, 0.98f, 1.0f, 1.0f);
            renderer.guiText(32, 60, "Java -> JNI -> Vulkan -> RGBA8 pixels", 13, 0.62f, 0.72f, 0.84f, 1.0f);
            renderer.guiText(32, 82, "offscreen " + width + "x" + height + " | offscreen capture", 13,
                    0.36f, 0.88f, 0.96f, 1.0f);
            renderer.guiText(32, 100, "cube + sphere + custom mesh + textures + text", 12,
                    0.80f, 0.84f, 0.91f, 1.0f);

            // Texture preview (top-right), shows a sub-region of the checker texture.
            float preview = 72;
            float px = w - preview - 22;
            renderer.guiRect(px - 8, 18, preview + 16, preview + 36, 0.04f, 0.05f, 0.09f, 0.78f);
            renderer.guiImageRegion(checker, px, 26, preview, preview, 0, 0, 0.5f, 0.5f,
                    1, 1, 1, 1);
            float labelW = renderer.measureText("checker.png", 12);
            renderer.guiText(px + (preview - labelW) * 0.5f, 100, "checker.png", 12,
                    0.80f, 0.84f, 0.91f, 1.0f);

            // Bottom status strip.
            String footer = "rendered by vitrona-jni | custom Java mesh: " + pyramid + " | checker texture: " + checker;
            float footerW = renderer.measureText(footer, 12.5f);
            renderer.guiRect((w - footerW) * 0.5f - 14, h - 42, footerW + 28, 26, 0.04f, 0.05f, 0.09f, 0.72f);
            renderer.guiText((w - footerW) * 0.5f, h - 36, footer, 12.5f, 0.86f, 0.89f, 0.94f, 1.0f);

            int outcome = renderer.endFrame();
            if (outcome != VitronaNative.OUTCOME_OFFSCREEN) {
                throw new IllegalStateException("unexpected frame outcome: " + outcome);
            }

            byte[] rgba = new byte[width * height * 4];
            int copied = renderer.copyPixels(rgba);
            if (copied != rgba.length) {
                throw new IllegalStateException("copyPixels wrote " + copied + " of " + rgba.length);
            }
            writePng(output, width, height, rgba);
            System.out.println("wrote " + output + " (" + width + "x" + height + ", " + copied + " bytes)");

            // Exercise pixels() and resize().
            byte[] pixelsCopy = renderer.pixels();
            if (pixelsCopy.length != rgba.length) {
                throw new IllegalStateException("pixels() length mismatch");
            }
            renderer.resize(320, 180);
            float[] smallParams = params.clone();
            renderer.beginFrame(smallParams);
            renderer.drawMesh(VitronaNative.MESH_CUBE, identity());
            renderer.guiText(10, 10, "resized", 16, 1, 1, 1, 1);
            renderer.endFrame();
            byte[] small = renderer.pixels();
            if (small.length != 320 * 180 * 4 || renderer.width() != 320 || renderer.height() != 180) {
                throw new IllegalStateException("resize check failed, got " + renderer.width() + "x" + renderer.height());
            }
            System.out.println("resize check ok (" + small.length + " bytes)");

            renderer.destroyMesh(pyramid);
            renderer.destroyTexture(checker);
            System.out.println("JNI demo finished successfully");
        }
    }

    // -----------------------------------------------------------------------------------------
    // Helpers
    // -----------------------------------------------------------------------------------------

    /** Converts a display sRGB channel to linear (Vitrona frame parameters use linear colours). */
    private static float srgb(double c) {
        return (float) (c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4));
    }

    private static float[] identity() {
        float[] m = new float[16];
        m[0] = m[5] = m[10] = m[15] = 1;
        return m;
    }

    private static float[] translation(float x, float y, float z) {
        float[] m = identity();
        m[12] = x;
        m[13] = y;
        m[14] = z;
        return m;
    }

    private static float[] scale(float x, float y, float z) {
        float[] m = new float[16];
        m[0] = x;
        m[5] = y;
        m[10] = z;
        m[15] = 1;
        return m;
    }

    private static float[] rotY(float angle) {
        float c = (float) Math.cos(angle);
        float s = (float) Math.sin(angle);
        float[] m = identity();
        m[0] = c;
        m[2] = -s;
        m[8] = s;
        m[10] = c;
        return m;
    }

    /** Column-major 4x4 multiply: returns a * b. */
    private static float[] multiply(float[] a, float[] b) {
        float[] r = new float[16];
        for (int col = 0; col < 4; col++) {
            for (int row = 0; row < 4; row++) {
                float sum = 0;
                for (int k = 0; k < 4; k++) {
                    sum += a[k * 4 + row] * b[col * 4 + k];
                }
                r[col * 4 + row] = sum;
            }
        }
        return r;
    }

    private static final class MeshBuilder {
        final List<Float> vertices = new ArrayList<>();
        final List<Integer> indices = new ArrayList<>();
        int vertexCount = 0;

        void triangle(float[] p0, float[] p1, float[] p2, float[] uv0, float[] uv1, float[] uv2) {
            float[] n = normalize(cross(sub(p1, p0), sub(p2, p0)));
            int base = vertexCount;
            addVertex(p0, n, uv0);
            addVertex(p1, n, uv1);
            addVertex(p2, n, uv2);
            indices.add(base);
            indices.add(base + 1);
            indices.add(base + 2);
        }

        private void addVertex(float[] p, float[] n, float[] uv) {
            vertices.add(p[0]); vertices.add(p[1]); vertices.add(p[2]);
            vertices.add(n[0]); vertices.add(n[1]); vertices.add(n[2]);
            vertices.add(uv[0]); vertices.add(uv[1]);
            vertices.add(1f); vertices.add(1f); vertices.add(1f); vertices.add(1f);
            vertexCount++;
        }
    }

    private static float[] sub(float[] a, float[] b) {
        return new float[] { a[0] - b[0], a[1] - b[1], a[2] - b[2] };
    }

    private static float[] cross(float[] a, float[] b) {
        return new float[] {
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0]
        };
    }

    private static float[] normalize(float[] v) {
        float len = (float) Math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        if (len < 1e-8f) {
            return new float[] { 0, 1, 0 };
        }
        return new float[] { v[0] / len, v[1] / len, v[2] / len };
    }

    /** Square pyramid with base at y = -0.5 and apex at y = 1.1 (flat-shaded). */
    private static float[] buildPyramid() {
        float[] apex = { 0, 1.1f, 0 };
        float[][] base = {
            { -0.8f, -0.5f, -0.8f },
            { 0.8f, -0.5f, -0.8f },
            { 0.8f, -0.5f, 0.8f },
            { -0.8f, -0.5f, 0.8f }
        };
        float[][] uv = { { 0, 1 }, { 1, 1 }, { 0.5f, 0 } };
        MeshBuilder builder = new MeshBuilder();
        for (int i = 0; i < 4; i++) {
            float[] b0 = base[i];
            float[] b1 = base[(i + 1) % 4];
            // Outward-facing side triangle: (b1, b0, apex).
            builder.triangle(b1, b0, apex, uv[0], uv[1], uv[2]);
        }
        // Base (outward -Y).
        builder.triangle(base[0], base[1], base[2], uv[0], uv[1], uv[2]);
        builder.triangle(base[0], base[2], base[3], uv[0], uv[1], uv[2]);
        float[] result = new float[builder.vertices.size()];
        for (int i = 0; i < result.length; i++) {
            result[i] = builder.vertices.get(i);
        }
        return result;
    }

    private static void writePng(String path, int width, int height, byte[] rgba) throws Exception {
        BufferedImage image = new BufferedImage(width, height, BufferedImage.TYPE_INT_ARGB);
        int[] argb = new int[width * height];
        for (int i = 0; i < argb.length; i++) {
            int r = rgba[i * 4] & 0xff;
            int g = rgba[i * 4 + 1] & 0xff;
            int b = rgba[i * 4 + 2] & 0xff;
            int a = rgba[i * 4 + 3] & 0xff;
            argb[i] = (a << 24) | (r << 16) | (g << 8) | b;
        }
        image.setRGB(0, 0, width, height, argb, 0, width);
        ImageIO.write(image, "png", new File(path));
    }
}
