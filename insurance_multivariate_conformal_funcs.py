"""مولّد تلقائياً — مكتبة insurance_multivariate_conformal لـ APL.

مكتبة insurance_multivariate_conformal للغة APL.

كل الأسماء وُلّدت آلياً من معرّفات الحزمة الحقيقية insurance_multivariate_conformal، وتُرجم كل اسم إلى مسار
Python كامل. كل عنصر يشير إلى كائن Python حقيقي في الحزمة.
"""

import re

INSURANCE_MULTIVARIATE_CONFORMAL_FUNCS = {
    "ينسورانك_مولتيفاريات_كونفورمال_بريديكتور_جوينت_كونفورمال_بريديكتور": "insurance_multivariate_conformal.predictor.JointConformalPredictor",
    "ينسورانك_مولتيفاريات_كونفورمال_بريديكتور_جوينت_كونفورمال_بريديكتور_بريديكت": "insurance_multivariate_conformal.predictor.JointConformalPredictor.predict",
    "ينسورانك_مولتيفاريات_كونفورمال_بريديكتور_جوينت_كونفورمال_بريديكتور_كاليبرات": "insurance_multivariate_conformal.predictor.JointConformalPredictor.calibrate",
    "ينسورانك_مولتيفاريات_كونفورمال_بريديكتور_جوينت_كونفورمال_بريديكتور_كاليبراتيون_سوماري": "insurance_multivariate_conformal.predictor.JointConformalPredictor.calibration_summary",
    "ينسورانك_مولتيفاريات_كونفورمال_بريديكتور_جوينت_كونفورمال_بريديكتور_هل_كاليبراتيد": "insurance_multivariate_conformal.predictor.JointConformalPredictor.is_calibrated",
    "ينسورانك_مولتيفاريات_كونفورمال_داتاسيتس_ماك_فيتيد_موديلس": "insurance_multivariate_conformal.datasets.make_fitted_models",
    "ينسورانك_مولتيفاريات_كونفورمال_داتاسيتس_ماك_موتور_فريكوينسي_سيفيريتي": "insurance_multivariate_conformal.datasets.make_motor_frequency_severity",
    "ينسورانك_مولتيفاريات_كونفورمال_داتاسيتس_ماك_هوم_مولتي_بيريل": "insurance_multivariate_conformal.datasets.make_home_multi_peril",
    "ينسورانك_مولتيفاريات_كونفورمال_دياجنوستيكس_كاليبراتيون_بلوت": "insurance_multivariate_conformal.diagnostics.calibration_plot",
    "ينسورانك_مولتيفاريات_كونفورمال_دياجنوستيكس_كوفيراج_ريبورت": "insurance_multivariate_conformal.diagnostics.coverage_report",
    "ينسورانك_مولتيفاريات_كونفورمال_دياجنوستيكس_كومبار_ميثودس": "insurance_multivariate_conformal.diagnostics.compare_methods",
    "ينسورانك_مولتيفاريات_كونفورمال_دياجنوستيكس_ويدث_حسب_ديمينسيون": "insurance_multivariate_conformal.diagnostics.width_by_dimension",
    "ينسورانك_مولتيفاريات_كونفورمال_ريجيونس_جوينت_بريديكتيون_ضبط": "insurance_multivariate_conformal.regions.JointPredictionSet",
    "ينسورانك_مولتيفاريات_كونفورمال_ريجيونس_جوينت_بريديكتيون_ضبط_إلى_بولارس": "insurance_multivariate_conformal.regions.JointPredictionSet.to_polars",
    "ينسورانك_مولتيفاريات_كونفورمال_ريجيونس_جوينت_بريديكتيون_ضبط_جوينت_كوفيراج_تشيك": "insurance_multivariate_conformal.regions.JointPredictionSet.joint_coverage_check",
    "ينسورانك_مولتيفاريات_كونفورمال_ريجيونس_جوينت_بريديكتيون_ضبط_سوماري": "insurance_multivariate_conformal.regions.JointPredictionSet.summary",
    "ينسورانك_مولتيفاريات_كونفورمال_ريجيونس_جوينت_بريديكتيون_ضبط_فولوم": "insurance_multivariate_conformal.regions.JointPredictionSet.volume",
    "ينسورانك_مولتيفاريات_كونفورمال_ريجيونس_جوينت_بريديكتيون_ضبط_مارجينال_كوفيراج_راتيس": "insurance_multivariate_conformal.regions.JointPredictionSet.marginal_coverage_rates",
    "ينسورانك_مولتيفاريات_كونفورمال_ريجيونس_جوينت_بريديكتيون_ضبط_مارجينال_ينتيرفالس": "insurance_multivariate_conformal.regions.JointPredictionSet.marginal_intervals",
    "ينسورانك_مولتيفاريات_كونفورمال_ريجيونس_جوينت_بريديكتيون_ضبط_يحتوي": "insurance_multivariate_conformal.regions.JointPredictionSet.contains",
    "ينسورانك_مولتيفاريات_كونفورمال_سكر_SCR_نتيجة": "insurance_multivariate_conformal.scr.SCRResult",
    "ينسورانك_مولتيفاريات_كونفورمال_سكر_SCR_نتيجة_بوتستراب_سي": "insurance_multivariate_conformal.scr.SCRResult.bootstrap_ci",
    "ينسورانك_مولتيفاريات_كونفورمال_سكر_SCR_نتيجة_سوماري": "insurance_multivariate_conformal.scr.SCRResult.summary",
    "ينسورانك_مولتيفاريات_كونفورمال_سكر_سكر_ريبورت": "insurance_multivariate_conformal.scr.scr_report",
    "ينسورانك_مولتيفاريات_كونفورمال_سكر_سولفينسي_كابيتال_يستيماتور": "insurance_multivariate_conformal.scr.SolvencyCapitalEstimator",
    "ينسورانك_مولتيفاريات_كونفورمال_سكر_سولفينسي_كابيتال_يستيماتور_كاليبرات": "insurance_multivariate_conformal.scr.SolvencyCapitalEstimator.calibrate",
    "ينسورانك_مولتيفاريات_كونفورمال_سكر_سولفينسي_كابيتال_يستيماتور_يستيمات": "insurance_multivariate_conformal.scr.SolvencyCapitalEstimator.estimate",
    "ينسورانك_مولتيفاريات_كونفورمال_سكوريس_ابسولوت_ريسيدوال_سكور": "insurance_multivariate_conformal.scores.absolute_residual_score",
    "ينسورانك_مولتيفاريات_كونفورمال_سكوريس_بويسون_ديفيانك_سكور": "insurance_multivariate_conformal.scores.poisson_deviance_score",
    "ينسورانك_مولتيفاريات_كونفورمال_سكوريس_تويدي_ديفيانك_سكور": "insurance_multivariate_conformal.scores.tweedie_deviance_score",
    "ينسورانك_مولتيفاريات_كونفورمال_سكوريس_جاما_ديفيانك_سكور": "insurance_multivariate_conformal.scores.gamma_deviance_score",
    "ينسورانك_مولتيفاريات_كونفورمال_سكوريس_نورماليزيد_ريسيدوال_سكور": "insurance_multivariate_conformal.scores.normalized_residual_score",
    "ينسورانك_مولتيفاريات_كونفورمال_كاليبراتيون_كاليبرات": "insurance_multivariate_conformal.calibration.calibrate",
    "ينسورانك_مولتيفاريات_كونفورمال_كاليبراتيون_كاليبراتيد_سكوريس": "insurance_multivariate_conformal.calibration.CalibratedScores",
    "ينسورانك_مولتيفاريات_كونفورمال_كاليبراتيون_كاليبراتيد_سكوريس_أقصى_سكوريس": "insurance_multivariate_conformal.calibration.CalibratedScores.max_scores",
    "ينسورانك_مولتيفاريات_كونفورمال_كاليبراتيون_كاليبراتيد_سكوريس_ستاندارديزيد_ريسيدوالس": "insurance_multivariate_conformal.calibration.CalibratedScores.standardized_residuals",
    "ينسورانك_مولتيفاريات_كونفورمال_كاليبراتيون_كاليبراتيد_سكوريس_ينتيرفال_هالف_ويدثس": "insurance_multivariate_conformal.calibration.CalibratedScores.interval_half_widths",
    "ينسورانك_مولتيفاريات_كونفورمال_كاليبراتيون_كومبوت_ريسيدوالس": "insurance_multivariate_conformal.calibration.compute_residuals",
    "ينسورانك_مولتيفاريات_كونفورمال_ميثودس_بونفيروني_كوانتيل": "insurance_multivariate_conformal.methods.bonferroni_quantile",
    "ينسورانك_مولتيفاريات_كونفورمال_ميثودس_جوك_كوانتيل": "insurance_multivariate_conformal.methods.gwc_quantile",
    "ينسورانك_مولتيفاريات_كونفورمال_ميثودس_سيداك_كوانتيل": "insurance_multivariate_conformal.methods.sidak_quantile",
    "ينسورانك_مولتيفاريات_كونفورمال_ميثودس_لوك_كوانتيل": "insurance_multivariate_conformal.methods.lwc_quantile",
    "ينسورانك_مولتيفاريات_كونفورمال_ميثودس_لوك_كوانتيل_يكساكت": "insurance_multivariate_conformal.methods.lwc_quantile_exact",
}

INSURANCE_MULTIVARIATE_CONFORMAL_CONSTS = {
}

IMPORT_MODULES = ['insurance_multivariate_conformal', 'insurance_multivariate_conformal.calibration', 'insurance_multivariate_conformal.datasets', 'insurance_multivariate_conformal.diagnostics', 'insurance_multivariate_conformal.methods', 'insurance_multivariate_conformal.predictor', 'insurance_multivariate_conformal.regions', 'insurance_multivariate_conformal.scores', 'insurance_multivariate_conformal.scr']
IMPORT_CHECK = r"(?<![\w.])(?:insurance_multivariate_conformal)\."
IMPORT_STATEMENT = "import " + ", ".join(IMPORT_MODULES)

INSURANCE_MULTIVARIATE_CONFORMAL_HELP = [
    "# insurance_multivariate_conformal - مكتبة insurance_multivariate_conformal للغة APL",
]

_INSURANCE_MULTIVARIATE_CONFORMAL_TOKEN = re.compile(
    r"(?P<dot>\.)?"
    r"(?P<word>(?!\d)[\w\u064B-\u065F\u0670]+)"
    r"(?P<open>\s*\()?"
)

USER_NAMES = set()


def _insurance_multivariate_conformal_replace(match):
    dot = match.group("dot")
    word = match.group("word")
    open_paren = match.group("open")
    if word in USER_NAMES:
        return match.group(0)
    if dot:
        return match.group(0)
    if word in INSURANCE_MULTIVARIATE_CONFORMAL_CONSTS:
        return INSURANCE_MULTIVARIATE_CONFORMAL_CONSTS[word]
    if word in INSURANCE_MULTIVARIATE_CONFORMAL_FUNCS:
        return INSURANCE_MULTIVARIATE_CONFORMAL_FUNCS[word] + (open_paren or "")
    return match.group(0)


def INSURANCE_MULTIVARIATE_CONFORMAL_SUBSTITUTE(text):
    """يترجم كلمات المكتبة في نص واحد ويُرجع المترجم."""
    if not text:
        return text
    return _INSURANCE_MULTIVARIATE_CONFORMAL_TOKEN.sub(_insurance_multivariate_conformal_replace, text)
