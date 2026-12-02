(() => {
  const opening = document.getElementById('opening');
  const closing = document.getElementById('closing');
  const selection = document.getElementById('selection');
  function selectFilm() {
    selection.href = 'media/' + opening.value + '-' + closing.value + '.mp4';
    selection.setAttribute('aria-label', '单独播放' + opening.selectedOptions[0].text + '开场、' + closing.selectedOptions[0].text + '收尾版本');
  }
  opening.addEventListener('change', selectFilm);
  closing.addEventListener('change', selectFilm);
  selectFilm();
})();
