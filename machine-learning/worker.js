importScripts('https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@latest');

const MODEL_PATH = `yolov5n_web_model/model.json`;
const LABELS_PATH = `yolov5n_web_model/labels.json`;
const INPUT_MODEL_DIMENSIONS = 640;

let _labels = [];
let _model = null;

//carregando o modelo
async function loadModelAndLabels() {
    try {
        //verificando se o TensorFlow.js está pronto
        await tf.ready();

        const labelsResponse = await fetch(LABELS_PATH);

        _labels = await labelsResponse.json();

        _model = await tf.loadGraphModel(MODEL_PATH);

        //aquecer o modelo com uma entrada dummy
        const dummyInput = tf.ones(_model.inputs[0].shape);
        //executar o modelo para compilar e otimizar as operações
        await _model.executeAsync(dummyInput);
        //remove da menória
        tf.dispose(dummyInput);

        postMessage({ type: 'model-loaded' });
    } catch (error) {
        console.error('Error loading model or labels:', error);
        throw error;
    }
}

/**
 * Pré-processa a imagem para o formato aceito pelo YOLO:640 X 640
 * - tf.browser.fromPixels(): converte ImageBitmap/ImageData para tensor [H, W, 3]
 * - tf.image.resizeBilinear(): redimensiona para [INPUT_MODEL_DIMENSIONS, INPUT_MODEL_DIMENSIONS]
 * - .div(255): normaliza os valores para [0, 1]
 * - .expandDims(0): adiciona dimensão batch [1, H, W, 3]
 *
 * Uso de tf.tidy():
 * - Garante que tensores temporários serão descartados automaticamente,
 *   evitando vazamento de memória.
 */

function preprocessImage(imageData) {
    return tf.tidy(() => {
        //converter a imagem para um tensor
        const imgTensor = tf.browser.fromPixels(imageData);

        //redimensionar a imagem para o tamanho esperado pelo modelo (ex: 640x640)
        //normalizar os valores dos pixels para o intervalo [0, 1]
        //adicionar uma dimensão de lote (batch) para compatibilidade com o modelo
        return tf.image
            .resizeBilinear(imgTensor, [INPUT_MODEL_DIMENSIONS, INPUT_MODEL_DIMENSIONS])
            .div(255)
            .expandDims(0);
    });
}

async function runInference(inputTensor) {
    try {
        const outputTensor = await _model.executeAsync(inputTensor);
        tf.dispose(inputTensor);

        //assume que as 3 primeiras saídas são as caixas delimitadoras(boxes), as próximas 3 são as pontuações(scores) e as últimas 3 são as classes
        const [boxes, scores, classes] = outputTensor.slice(0, 3);
        const [boxesData, scoresData, classesData] = await Promise.all([
            boxes.data(),
            scores.data(),
            classes.data()
        ]);

        outputTensor.forEach(tensor => tf.dispose(tensor));

        return {
            boxes: boxesData,
            scores: scoresData,
            classes: classesData
        };
    } catch (error) {
        console.error('Error during inference:', error);
        throw error;
    }
}

// Inicializa o modelo ao carregar o worker
loadModelAndLabels();

self.onmessage = async ({ data }) => {
    if (data.type !== 'predict') return;

    if (!_model) {
        console.warn('Modelo ainda não carregado');
        return;
    }

    const input = preprocessImage(data.image);
    const { width, height } = data.image;

    const inferenceResults = await runInference(input);

    debugger;
    postMessage({
        type: 'prediction',
        x: 400,
        y: 400,
        score: 0
    });


};

console.log('🧠 YOLOv5n Web Worker initialized');
