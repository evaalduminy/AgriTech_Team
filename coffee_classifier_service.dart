import 'dart:io';
import 'dart:typed_data';
import 'package:image/image.dart' as img;
import 'package:tflite_flutter/tflite_flutter.dart';

/// خدمة التشخيص الميداني لأمراض أوراق البن باستخدام التكميم المتسلسل ثنائي المراحل
class CoffeeClassifierService {
  late final Interpreter _gatekeeperInterpreter;
  late final Interpreter _diseaseInterpreter;

  /// عتبة قبول الحارس الأمني لعزل الصور الخارجة عن النطاق (غير الأوراق)
  static const double gatekeeperThreshold = 0.25;

  /// عتبة الثقة التشخيصية الدنيا لاعتماد نتيجة المرض (الرفض الذكي)
  static const double diseaseThreshold = 0.85;

  /// القائمة الرسمية المعتمدة للفئات الأربع النهائية مطابقة لنموذج TFLite
  static const List<String> classNames = [
    'Fungal_Disease',
    'Healthy',
    'Miner',
    'Phoma',
  ];

  /// تحميل نموذجي الحارس الثنائي والمصنف الرباعي المكيف من مجلد الأصول
  Future<void> loadModels() async {
    _gatekeeperInterpreter = await Interpreter.fromAsset(
      'assets/gatekeeper_leaf_filter.tflite',
    );
    _diseaseInterpreter = await Interpreter.fromAsset(
      'assets/coffee_model_adapted_v5.tflite',
    );
  }

  /// تحويل قص مربع من الصورة إلى موتر محجّم (224x224) ومطبّع [-1.0, 1.0]
  Float32List _encodeResizedTensor(img.Image squareCrop) {
    final resized = img.copyResize(squareCrop, width: 224, height: 224);
    final buffer = Float32List(1 * 224 * 224 * 3);
    int index = 0;

    // معايرة القيم اللونية وفق معيار MobileNetV2
    for (int y = 0; y < 224; y++) {
      for (int x = 0; x < 224; x++) {
        final pixel = resized.getPixel(x, y);
        buffer[index++] = (pixel.r / 127.5) - 1.0;
        buffer[index++] = (pixel.g / 127.5) - 1.0;
        buffer[index++] = (pixel.b / 127.5) - 1.0;
      }
    }
    return buffer;
  }

  /// توليد 5 نسخ تعزيز أثناء الاختبار (الأصلية، قلب أفقي، قلب عمودي، تدوير +10، قص مركزي 90%)
  List<Float32List> _buildTtaTensors(File imageFile) {
    final decoded = img.decodeImage(imageFile.readAsBytesSync());
    if (decoded == null) {
      throw ArgumentError('تعذر فك ترميز ملف الصورة المحدد.');
    }

    // اقتطاع مربع مركزي (1:1) لمنع تشويه النسب الهندسية للورقة
    final minDim = decoded.width < decoded.height ? decoded.width : decoded.height;
    final cropped = img.copyCrop(
      decoded,
      x: (decoded.width - minDim) ~/ 2,
      y: (decoded.height - minDim) ~/ 2,
      width: minDim,
      height: minDim,
    );

    // تدوير +10 درجات مع الحفاظ على القص المركزي بنفس الأبعاد المربعة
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

    // القص المركزي بنسبة 90% داخل الإطار المربع
    final crop90Dim = (minDim * 0.90).round().clamp(1, minDim);
    final crop90Offset = (minDim - crop90Dim) ~/ 2;
    final centerCrop90 = img.copyCrop(
      cropped,
      x: crop90Offset,
      y: crop90Offset,
      width: crop90Dim,
      height: crop90Dim,
    );

    return [
      _encodeResizedTensor(cropped),
      _encodeResizedTensor(img.flipHorizontal(cropped.clone())),
      _encodeResizedTensor(img.flipVertical(cropped.clone())),
      _encodeResizedTensor(rotated),
      _encodeResizedTensor(centerCrop90),
    ];
  }

  /// تنفيذ الاستدلال المتسلسل مع TTA وإرجاع قرار القبول أو الرفض الذكي مع الاحتمالات
  Map<String, dynamic> predict(File imageFile) {
    final ttaTensors = _buildTtaTensors(imageFile);
    final originalTensor = ttaTensors[0].reshape([1, 224, 224, 3]);

    // المرحلة الأولى: التحقق من أن الصورة تمثل ورقة نباتية عبر نموذج الحارس
    final gatekeeperOutput = List.filled(1, 0.0).reshape([1, 1]);
    _gatekeeperInterpreter.run(originalTensor, gatekeeperOutput);
    final double gatekeeperScore = (gatekeeperOutput[0][0] as num).toDouble();

    if (gatekeeperScore < gatekeeperThreshold) {
      return {
        'status': 'Rejected',
        'stage': 'Gatekeeper_OOD_Filter',
        'decision': 'Not_A_Leaf',
        'gatekeeper_score': gatekeeperScore,
        'message': 'الصورة الملتقطة لا تحتوي على ورقة بن صالحة.',
      };
    }

    // المرحلة الثانية: تشغيل النسخ الخمس وحساب متوسط احتمالات Softmax
    final List<double> probabilities = List.filled(classNames.length, 0.0);
    for (final tensorBuffer in ttaTensors) {
      final diseaseInput = tensorBuffer.reshape([1, 224, 224, 3]);
      final diseaseOutput = List.filled(4, 0.0).reshape([1, 4]);
      _diseaseInterpreter.run(diseaseInput, diseaseOutput);
      for (int i = 0; i < classNames.length; i++) {
        probabilities[i] += (diseaseOutput[0][i] as num).toDouble();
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

    final Map<String, double> probMap = {};
    for (int i = 0; i < classNames.length; i++) {
      probMap[classNames[i]] = probabilities[i];
    }

    // تطبيق صمام الرفض الذكي لحماية المزارع من القرارات ضعيفة الثقة
    if (maxConfidence < diseaseThreshold) {
      return {
        'status': 'Rejected',
        'stage': 'Smart_Rejection_Threshold',
        'decision': 'Uncertain',
        'gatekeeper_score': gatekeeperScore,
        'top_candidate': classNames[bestIndex],
        'confidence': maxConfidence,
        'probabilities': probMap,
        'message': 'التشخيص غير مؤكد بدقة كافية. يرجى إعادة التصوير بإضاءة أوضح.',
      };
    }

    return {
      'status': 'Accepted',
      'stage': 'Confirmed_Diagnosis',
      'decision': classNames[bestIndex],
      'gatekeeper_score': gatekeeperScore,
      'confidence': maxConfidence,
      'probabilities': probMap,
    };
  }

  /// تحرير موارد المفسرات عند إغلاق الخدمة
  void dispose() {
    _gatekeeperInterpreter.close();
    _diseaseInterpreter.close();
  }
}
