"""Keep the synthetic gallery separate from the frozen 302-file export."""
import shutil

import pytest

from experiments.CelebA import package_paper as package


def test_checkout_includes_both_celeba_packages():
    package.verify(package.DEFAULT_OUTPUT)


def test_synthetic_gallery_integrity(tmp_path):
    original = package.DEFAULT_OUTPUT
    source = original / package.SUPPLEMENT
    gallery = tmp_path / package.SUPPLEMENT
    reference = 'publication_figures_20261003_v2/COMPLETE.json'
    (tmp_path / reference).parent.mkdir()
    shutil.copyfile(original / reference, tmp_path / reference)
    with pytest.raises(ValueError, match='verification record'):
        package.verify_supplement(tmp_path)

    shutil.copytree(source, gallery)
    assert package.verify_supplement(tmp_path) == {
        str(p.relative_to(tmp_path)) for p in gallery.iterdir()
    }
    (gallery / 'selected_images.csv').write_bytes(b'changed')
    with pytest.raises(ValueError, match='selected_images.csv'):
        package.verify_supplement(tmp_path)
    (gallery / 'verification.json').write_text('{}')
    with pytest.raises(ValueError, match='verification record'):
        package.verify_supplement(tmp_path)
