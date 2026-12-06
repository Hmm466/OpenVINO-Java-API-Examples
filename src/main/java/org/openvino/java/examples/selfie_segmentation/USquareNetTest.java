package org.openvino.java.examples.selfie_segmentation;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.index.NDIndex;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import com.sun.jna.Pointer;
import org.bytedeco.javacv.OpenCVFrameConverter;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.Point;
import org.opencv.core.Size;
import org.opencv.highgui.HighGui;
import org.opencv.imgcodecs.Imgcodecs;
import org.opencv.imgproc.Imgproc;
import org.openvino.java.OpenVINO;
import org.openvino.java.core.*;
import org.openvino.java.domain.OvVersion;
import org.openvino.java.utils.Console;
import org.openvino.java.utils.FileUtils;

/**
 * https://github.com/xuebinqin/U-2-Net
 * openvino demo:https://github.com/openvinotoolkit/openvino_notebooks/blob/latest/notebooks/vision-background-removal/README.md
 */
public class USquareNetTest {
    private OpenVINO vino;
    private String imgPath = "coco_hollywood.jpg";
    private String modelPath = "u2net_lite.xml";

    public static void main(String[] args) {
        new USquareNetTest();
    }

    public USquareNetTest() {
        vino = OpenVINO.load();
        vino.loadCvDll();
        System.setProperty("jna.encoding", "utf-8");
        OvVersion version = vino.getVersion();
        Console.println("---- OpenVINO INFO----");
        Console.println("Description : %s", version.description);
        Console.println("Build number: %s", version.buildNumber);
        Core core = new Core();
        // -------- Step 2. Read a model --------
        Console.println("[INFO] Loading model files: %s", modelPath);
        Model model = core.readModel(modelPath);
        // -------- Step 3. Loading a model to the device --------
        CompiledModel compiledModel = core.compileModel(model, "GPU");
        // -------- Step 4. Create an infer request --------
        InferRequest inferRequest = compiledModel.createInferRequest();
        printModelInfo(model);

        float[] inputMean = new float[]{123.675f, 116.28f, 103.53f};
        float[] inputScale = new float[]{58.395f, 57.12f, 57.375f};
        Mat image = Imgcodecs.imread(imgPath);
        Imgproc.cvtColor(image, image, Imgproc.COLOR_BGR2RGB);

        Size size = new Size(512, 512);
        Mat resizedImage = new Mat(512, 512, CvType.CV_32FC3);
//        Imgproc.resize(image, resizedImage, size, 0, 0, Imgproc.INTER_AREA);
        Imgproc.resize(image, resizedImage, size);
        resizedImage.convertTo(resizedImage, CvType.CV_32FC3);
        float[] data1 = new float[resizedImage.cols() * resizedImage.rows() * resizedImage.channels()];
        resizedImage.get(0, 0, data1);
        NDManager manager = NDManager.newBaseManager();
        NDArray array = manager.create(data1);
        array = array.reshape(new Shape(resizedImage.rows(), resizedImage.cols(), resizedImage.channels()));
        array = array.transpose(2, 0, 1);

        float[] data = new float[512 * 512 * 3];
        resizedImage.get(0, 0, data);

        float[] new_data = new float[3 * 512 * 512];
        for (int i = 0; i < 512; i++) {
            for (int j = 0; j < 512; j++) {
                new_data[0 * 512 * 512 + i * 512 + j] = data[i * 512 * 3 + j * 3 + 2];
                new_data[1 * 512 * 512 + i * 512 + j] = data[i * 512 * 3 + j * 3];
                new_data[2 * 512 * 512 + i * 512 + j] = data[i * 512 * 3 + j * 3 + 1];
            }
        }
        Mat inputImage = new Mat(512, 512, CvType.CV_32FC3);
        data = array.toFloatArray();
        inputImage.put(0, 0, data);
        array = array.expandDims(0);
        array = array.sub(manager.create(new float[]{123.675F, 116.28F, 103.53F}).reshape(1, 3, 1, 1));
        array = array.divi(manager.create(new float[]{58.395F, 57.12F, 57.375F}).reshape(1, 3, 1, 1));
        inputImage = new Mat(512, 512, CvType.CV_32FC3);
        data = array.toFloatArray();
        inputImage.put(0, 0, data);

        // -------- Step 6. Set up input --------
        Tensor inputTensor = inferRequest.getInputTensor();
        float[] inputData = null;
        inputData = new Pointer(inputImage.dataAddr()).getFloatArray(0, 512 * 512);
        inputTensor.setData(inputData);
        // -------- Step 7. Do inference synchronously --------
        inferRequest.infer();

        Tensor outputTensor = inferRequest.getOutputTensor(0);
        int outputLength = (int) outputTensor.getSize();
        float[] outputData = outputTensor.getData(float[].class, outputLength);
        Mat result = new Mat(512, 512, CvType.CV_32FC1);
        result.put(0, 0, outputData);
        Imgproc.resize(result, result, new Size(image.width(), image.height()));
        for (int i = 0; i < image.height(); i++) {
            for (int j = 0; j < image.width(); j++) {
                if (result.at(float.class, i, j).getV() < 0.3) {
                    Point point = new Point(j, i);
                    double[] color = image.get((int) point.y, (int) point.x);
                    color = new double[]{255, 255, 255}; // 将透明度设置为 0
                    image.put((int) point.y, (int) point.x, color);
                }
            }
        }
        HighGui.imshow("result", image);
        HighGui.waitKey(0);
    }

    public static float interpolate(NDArray a, float x, float y) {
        int x0 = (int) Math.floor(x);
        int x1 = x0 + 1;
        int y0 = (int) Math.floor(y);
        int y1 = y0 + 1;
        float dx = x - x0;
        float dy = y - y0;

        NDArray q11 = a.get(new NDIndex(y0, x0));
        NDArray q21 = a.get(new NDIndex(y0, x1));
        NDArray q12 = a.get(new NDIndex(y1, x0));
        NDArray q22 = a.get(new NDIndex(y1, x1));

        float v1 = q11.getFloat();
        float v2 = q21.getFloat();
        float v3 = q12.getFloat();
        float v4 = q22.getFloat();

        float top = (1 - dx) * v1 + dx * v2;
        float bottom = (1 - dx) * v3 + dx * v4;
        float value = (1 - dy) * top + dy * bottom;

        return value;
    }

    private void printModelInfo(Model model) {
        Console.println("[INFO] model name: %s", model.getFriendlyName());
        Node inputNode = model.getConstInput(0);
        Console.println("[INFO]    inputs:");
        Console.println("[INFO]      input name: %s", inputNode.getName());
        Console.println("[INFO]      input shape: %s", inputNode.getShape().toString());
        inputNode.dispose();
        Node outputNode = model.getConstOutput(0);
        Console.println("[INFO]    outputs:");
        Console.println("[INFO]      output name: %s", outputNode.getName());
        Console.println("[INFO]      output shape: %s", outputNode.getShape().toString());
        outputNode.dispose();
    }
}
