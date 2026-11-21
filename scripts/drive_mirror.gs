// Set BEANTRACE_PASSWORD, INTAKE_URL and INSPECTIONS_FOLDER_ID in Script Properties.
function installMirror() {
  mirrorReviews();
  if (!ScriptApp.getProjectTriggers().some(t => t.getHandlerFunction() === 'mirrorReviews')) {
    ScriptApp.newTrigger('mirrorReviews').timeBased().everyMinutes(10).create();
  }
}

function mirrorReviews() {
  const lock = LockService.getScriptLock();
  if (!lock.tryLock(1000)) return;
  try {
    const config = PropertiesService.getScriptProperties().getProperties();
    const base = (config.INTAKE_URL || '').replace(/\/$/, '');
    if (!/^https:\/\/[a-z0-9.-]+$/.test(base) || !config.BEANTRACE_PASSWORD || !config.INSPECTIONS_FOLDER_ID) {
      throw new Error('Set the three Script Properties before installing the mirror.');
    }
    const folder = DriveApp.getFolderById(config.INSPECTIONS_FOLDER_ID);
    const options = {headers:{Authorization:'Basic '+Utilities.base64Encode('roaster:'+config.BEANTRACE_PASSWORD)},
                     followRedirects:false, muteHttpExceptions:true};
    function fetchPart(path) {
      const response = UrlFetchApp.fetch(base+'/feed'+path, options);
      if (response.getResponseCode() !== 200) throw new Error('Intake returned HTTP '+response.getResponseCode());
      return response.getBlob();
    }
    function chunks(prefix, count) {
      const parts = [];
      for (let i=0; i<count; i++) parts.push(fetchPart(prefix+i).getBytes());
      return [].concat.apply([], parts);
    }
    const records = JSON.parse(fetchPart('').getDataAsString()).records;
    const start = Date.now();
    for (const id of records) {
      if (Date.now()-start > 210000) break;
      if (!/^[0-9a-f]{32}\.[0-9a-f]{32}$/.test(id)) throw new Error('Invalid inspection ID.');
      if (folder.getFilesByName(id+'.zip').hasNext()) continue;
      const prefix = '/'+id+'/';
      const info = JSON.parse(fetchPart(prefix+'info').getDataAsString());
      const original = chunks(prefix+'part-',info.parts);
      const digest = Utilities.computeDigest(Utilities.DigestAlgorithm.SHA_256,original)
        .map(b => ('0'+(b & 255).toString(16)).slice(-2)).join('');
      if (original.length!==info.size || digest!==info.sha256) throw new Error('Original photo checksum mismatch.');
      const archive = chunks(prefix+'archive-',Math.ceil(info.archive_size/1048576));
      const files = Utilities.unzip(Utilities.newBlob(archive,'application/zip','tray.zip'));
      const ext = (original[0]&255)===255 ? 'jpg' : (original[0]&255)===137 ? 'png' : 'webp';
      files.push(Utilities.newBlob(original,'application/octet-stream','original.'+ext));
      files.push(fetchPart(prefix+'review.json').setName('review.json'));
      folder.createFile(Utilities.zip(files,id+'.zip'));
    }
  } finally {
    lock.releaseLock();
  }
}
