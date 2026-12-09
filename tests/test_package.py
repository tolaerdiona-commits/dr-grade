import dr_grade


def test_version_is_set():
    assert dr_grade.__version__


def test_grade_names_cover_all_classes():
    assert len(dr_grade.GRADE_NAMES) == dr_grade.NUM_CLASSES
