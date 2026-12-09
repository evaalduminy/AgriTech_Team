import 'dart:io';
import 'dart:typed_data';
import 'package:image/image.dart' as img;
import 'package:tflite_flutter/tflite_flutter.dart';

/// خدمة التشخيص الميداني لأمراض أوراق البن باستخدام التكميم المتسلسل ثنائي المراحل
class CoffeeClassifierService {
  // حقول قابلة للـ null لتفادي أخطاء التهيئة المكررة أو الاستدعاء قبل loadModels()
  Interpreter? _gatekeeperInterpreter;
  Interpreter? _diseaseInterpreter;

  /// عتبة قبول الحارس الأمني لعزل الصور الخارجة عن النطاق (غير الأوراق)
  static const double gatekeeperThreshold = 0.25;

  /// عتبة الثقة التشخيصية الدنيا لاعتماد نتيجة المرض (الرفض الذكي)
  static const double diseaseThreshold = 0.85;

  /// القائمة الرسمية المعتمدة للفئات الأربع النهائية
  static const List<String> classNames = [
    'Fungal_Disease',
    'Healthy',
    'Miner',
    'Phoma',
  ];

  /// تحميل النماذج — آمن لإعادة الاستدعاء بدون انهيار
  Future<void> loadModels() async {
    _gatekeeperInterpreter ??= await Interpreter.fromAsset(
      'assets/gatekeeper_leaf_filter.tflite',
    );
    _diseaseInterpreter ??= await Interpreter.fromAsset(
      'assets/coffee_model_adapted_v5.tflite',
    );
  }

  /// تحويل قص مربع إلى موتر محجّم (224x224) بالاستيفاء الثنائي ومطبّع [-1.0, 1.0]
  Float32List _encodeResizedTensor(img.Image squareCrop) {
    final resized = img.copyResize(
      squareCrop,
      width: 224,
      height: 224,
      interpolation: img.Interpolation.linear,
    );
    final buffer = Float32List(1 * 224 * 224 * 3);
    int index = 0;

    // معايرة القيم اللونية وفق معيار MobileNetV2 [-1.0, 1.0] بغض النظر عن عمق البت
    for (int y = 0; y < 224; y++) {
      for (int x = 0; x < 224; x++) {
        final pixel = resized.getPixel(x, y);
        buffer[index++] = (pixel.rNormalized * 2.0) - 1.0;
        buffer[index++] = (pixel.gNormalized * 2.0) - 1.0;
        buffer[index++] = (pixel.bNormalized * 2.0) - 1.0;
      }
    }
    return buffer;
  }

  /// توليد 5 نسخ تعزيز أثناء الاختبار: الأصلية، قلب أفقي، قلب عمودي، تدوير +10، قص مركزي 90%
  List<Float32List> _buildTtaTensors(File imageFile) {
    final bytes = imageFile.readAsBytesSync();
    final rawDecoded = img.decodeImage(bytes);
    if (rawDecoded == null) {
      throw ArgumentError('تعذر فك ترميز ملف الصورة المحدد.');
    }

    // تصحيح اتجاه EXIF لصور كاميرا الهاتف قبل القص المركزي
    final decoded = img.bakeOrientation(rawDecoded);

    final int minDim =
        decoded.width < decoded.height ? decoded.width : decoded.height;
    final cropped = img.copyCrop(
      decoded,
      x: (decoded.width - minDim) ~/ 2,
      y: (decoded.height - minDim) ~/ 2,
      width: minDim,
      height: minDim,
    );

    final rotatedExpanded = img.copyRotate(
      cropped,
      angle: 10,
      interpolation: img.Interpolation.linear,
    );
    final rotated = img.copyCrop(
      rotatedExpanded,
      x: (rotatedExpanded.width - minDim) ~/ 2,
      y: (rotatedExpanded.height - minDim) ~/ 2,
      width: minDim,
      height: minDim,
    );

    final int crop90Dim = (minDim * 0.90).round().clamp(1, minDim).toInt();
    final int crop90Offset = (minDim - crop90Dim) ~/ 2;
    final centerCrop90 = img.copyCrop(
      cropped,
      x: crop90Offset,
      y: crop90Offset,
      width: crop90Dim,
      height: crop90Dim,
    );

    // استخدام .clone() ضروري لأن flipHorizontal/flipVertical تعدّل الصورة في مكانها (in-place)
    return [
      _encodeResizedTensor(cropped),
      _encodeResizedTensor(img.flipHorizontal(cropped.clone())),
      _encodeResizedTensor(img.flipVertical(cropped.clone())),
      _encodeResizedTensor(rotated),
      _encodeResizedTensor(centerCrop90),
    ];
  }

  /// تنفيذ الاستدلال المتسلسل مع TTA وإرجاع قرار القبول أو الرفض الذكي
  Map<String, dynamic> predict(File imageFile) {
    final gatekeeper = _gatekeeperInterpreter;
    final disease = _diseaseInterpreter;
    if (gatekeeper == null || disease == null) {
      throw StateError(
        'لم يتم تحميل النماذج. استدعِ loadModels() قبل الاستدلال.',
      );
    }

    final ttaTensors = _buildTtaTensors(imageFile);

    // ======= المرحلة 1: الحارس الأمني =======
    final gatekeeperOutput = <List<double>>[
      <double>[0.0],
    ];
    gatekeeper.run(
      ttaTensors[0].reshape<double>(<int>[1, 224, 224, 3]),
      gatekeeperOutput,
    );
    final double gatekeeperScore = gatekeeperOutput[0][0];

    if (gatekeeperScore < gatekeeperThreshold) {
      return <String, dynamic>{
        'status': 'Rejected',
        'stage': 'Gatekeeper_OOD_Filter',
        'decision': 'Not_A_Leaf',
        'gatekeeper_score': gatekeeperScore,
        'message': 'الصورة الملتقطة لا تحتوي على ورقة بن صالحة.',
      };
    }

    // ======= المرحلة 2: التشخيص مع 5x TTA =======
    final probabilities = List<double>.filled(classNames.length, 0.0);

    for (final tensorBuffer in ttaTensors) {
      final diseaseOutput = <List<double>>[
        List<double>.filled(classNames.length, 0.0),
      ];
      disease.run(
        tensorBuffer.reshape<double>(<int>[1, 224, 224, 3]),
        diseaseOutput,
      );
      for (int i = 0; i < classNames.length; i++) {
        probabilities[i] += diseaseOutput[0][i];
      }
    }

    for (int i = 0; i < classNames.length; i++) {
      probabilities[i] /= ttaTensors.length;
    }

    int bestIndex = 0;
    double maxConfidence = probabilities[0];
    for (int i = 1; i < probabilities.length; i++) {
      if (probabilities[i] > maxConfidence) {
        maxConfidence = probabilities[i];
        bestIndex = i;
      }
    }

    final Map<String, double> probMap = {
      for (int i = 0; i < classNames.length; i++) classNames[i]: probabilities[i],
    };

    if (maxConfidence < diseaseThreshold) {
      return <String, dynamic>{
        'status': 'Rejected',
        'stage': 'Smart_Rejection_Threshold',
        'decision': 'Uncertain',
        'gatekeeper_score': gatekeeperScore,
        'top_candidate': classNames[bestIndex],
        'confidence': maxConfidence,
        'probabilities': probMap,
        'message':
            'التشخيص غير مؤكد بدقة كافية. يرجى إعادة التصوير بإضاءة أوضح.',
      };
    }

    return <String, dynamic>{
      'status': 'Accepted',
      'stage': 'Confirmed_Diagnosis',
      'decision': classNames[bestIndex],
      'gatekeeper_score': gatekeeperScore,
      'confidence': maxConfidence,
      'probabilities': probMap,
    };
  }

  /// تحرير الموارد — آمن حتى لو لم تُهيّأ النماذج
  void dispose() {
    _gatekeeperInterpreter?.close();
    _diseaseInterpreter?.close();
    _gatekeeperInterpreter = null;
    _diseaseInterpreter = null;
  }
}
