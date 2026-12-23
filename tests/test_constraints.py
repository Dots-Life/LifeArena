from life_arena.domains.video_edit.constraints import from_brief


def test_explicit_chinese_constraints_are_extracted():
    assert from_brief("75–120 秒，1920×1080，16:9 横屏") == {
        "required_artifacts": ["final.mp4"],
        "duration_range": [75.0, 120.0],
        "resolution": [1920, 1080],
        "aspect_ratio": [16, 9],
    }


def test_creative_or_approximate_language_is_not_made_into_a_fake_constraint():
    result = from_brief("大约一分钟、轻松自然、节奏舒服")
    assert result == {"required_artifacts": ["final.mp4"]}


def test_english_duration_and_vertical_ratio_are_supported():
    result = from_brief("60 to 90 seconds, 9:16")
    assert result["duration_range"] == [60.0, 90.0]
    assert result["aspect_ratio"] == [9, 16]
