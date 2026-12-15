"""Dedicated guard tests for strict commercial-use license allow-list and NC/unknown rejection."""

from __future__ import annotations

import pytest

from app.services.licensing import (
    is_commercial_safe_license,
    normalize_commercial_license,
)
from app.services.photo_providers import (
    normalize_nasa_results,
    normalize_openverse_results,
    normalize_wikimedia_results,
)


@pytest.mark.parametrize(
    ("raw_license", "license_url", "expected"),
    [
        ("CC0", None, "CC0 1.0"),
        ("cc0 1.0", "https://creativecommons.org/publicdomain/zero/1.0/", "CC0 1.0"),
        ("Public Domain", None, "Public Domain"),
        ("PDM", "https://creativecommons.org/publicdomain/mark/1.0/", "Public Domain"),
        ("PD-USGov-NASA", None, "Public Domain (NASA)"),
        ("CC-BY 4.0", None, "CC-BY 4.0"),
        ("by", "https://creativecommons.org/licenses/by/4.0/", "CC-BY"),
        ("CC-BY-SA 3.0", None, "CC-BY-SA 3.0"),
        ("by-sa", "https://creativecommons.org/licenses/by-sa/4.0/", "CC-BY-SA"),
        ("Pexels License", None, "Pexels License"),
        ("Pixabay Content License", None, "Pixabay Content License"),
    ],
)
def test_commercial_allow_list_accepts_permitted_licenses(
    raw_license: str,
    license_url: str | None,
    expected: str,
) -> None:
    assert normalize_commercial_license(raw_license, license_url=license_url) == expected
    assert is_commercial_safe_license(raw_license, license_url=license_url) is True


@pytest.mark.parametrize(
    ("raw_license", "license_url", "non_free"),
    [
        ("CC-BY-NC", None, False),
        ("CC-BY-NC 4.0", "https://creativecommons.org/licenses/by-nc/4.0/", False),
        ("CC-BY-NC-SA 4.0", None, False),
        ("CC-BY-NC-ND 4.0", None, False),
        ("by-nc", None, False),
        ("by-nc-sa", None, False),
        ("NonCommercial", None, False),
        ("Non-Commercial Use Only", None, False),
        ("CC-BY-ND 4.0", None, False),
        ("Fair Use", None, False),
        ("All Rights Reserved", None, False),
        ("Copyrighted", None, False),
        ("Editorial Use Only", None, False),
        ("Unknown License", None, False),
        ("GFDL", None, False),
        ("", None, False),
        (None, None, False),
        ("CC-BY 4.0", None, True),
        ("CC-BY 4.0", "https://creativecommons.org/licenses/by-nc/4.0/", False),
    ],
)
def test_commercial_guard_strictly_rejects_non_commercial_and_unknown(
    raw_license: str | None,
    license_url: str | None,
    non_free: bool,
) -> None:
    assert (
        normalize_commercial_license(
            raw_license,
            license_url=license_url,
            non_free=non_free,
        )
        is None
    )
    assert (
        is_commercial_safe_license(
            raw_license,
            license_url=license_url,
            non_free=non_free,
        )
        is False
    )


def test_provider_normalizers_strip_non_commercial_and_non_free_assets() -> None:
    openverse_clips = normalize_openverse_results(
        {
            "results": [
                {
                    "id": "ov_ok",
                    "url": "https://img.example.org/ok.jpg",
                    "license": "by",
                    "license_version": "4.0",
                    "width": 1200,
                    "height": 800,
                    "creator": "Alice",
                },
                {
                    "id": "ov_nc",
                    "url": "https://img.example.org/nc.jpg",
                    "license": "by-nc",
                    "license_version": "4.0",
                    "width": 1200,
                    "height": 800,
                    "creator": "Bob",
                },
                {
                    "id": "ov_unknown",
                    "url": "https://img.example.org/unk.jpg",
                    "license": "custom-restricted",
                    "width": 1200,
                    "height": 800,
                },
            ]
        }
    )
    assert [c.id for c in openverse_clips] == ["openverse:ov_ok"]

    wikimedia_clips = normalize_wikimedia_results(
        {
            "query": {
                "pages": {
                    "1": {
                        "pageid": 1,
                        "title": "File:Free.jpg",
                        "imageinfo": [
                            {
                                "url": "https://upload.wikimedia.org/free.jpg",
                                "width": 1280,
                                "height": 720,
                                "mime": "image/jpeg",
                                "extmetadata": {
                                    "LicenseShortName": {"value": "CC BY-SA 4.0"},
                                    "Artist": {"value": "Wikimedia User"},
                                },
                            }
                        ],
                    },
                    "2": {
                        "pageid": 2,
                        "title": "File:NonFree.jpg",
                        "imageinfo": [
                            {
                                "url": "https://upload.wikimedia.org/fairuse.jpg",
                                "width": 800,
                                "height": 600,
                                "mime": "image/jpeg",
                                "extmetadata": {
                                    "NonFree": {"value": "true"},
                                    "LicenseShortName": {"value": "Fair use"},
                                },
                            }
                        ],
                    },
                    "3": {
                        "pageid": 3,
                        "title": "File:NC.jpg",
                        "imageinfo": [
                            {
                                "url": "https://upload.wikimedia.org/nc.jpg",
                                "width": 800,
                                "height": 600,
                                "mime": "image/jpeg",
                                "extmetadata": {
                                    "LicenseShortName": {"value": "CC BY-NC-SA 4.0"},
                                },
                            }
                        ],
                    },
                }
            }
        }
    )
    assert [c.id for c in wikimedia_clips] == ["wikimedia:1"]

    nasa_clips = normalize_nasa_results(
        {
            "collection": {
                "items": [
                    {
                        "data": [{"nasa_id": "apollo_11_ok", "title": "Apollo 11 Eagle"}],
                        "links": [{"href": "https://images-assets.nasa.gov/apollo.jpg", "render": "image"}],
                    },
                    {
                        "data": [
                            {
                                "nasa_id": "nasa_nc_blocked",
                                "title": "Partner photo",
                                "secondary_creator": "Copyrighted non-commercial partner",
                            }
                        ],
                        "links": [{"href": "https://images-assets.nasa.gov/blocked.jpg", "render": "image"}],
                    },
                ]
            }
        }
    )
    assert [c.id for c in nasa_clips] == ["nasa:apollo_11_ok"]
