-- Sentinel Medical AI: gateway rule for Orthanc (docs/pacs_setup_guide_en.md, step 2).
--
-- Every report Sentinel files into this gateway is sent on to the clinic archive.
-- A report is recognised by two things together: modality DOC (a DICOM Encapsulated PDF)
-- and its origin, the REST API (Sentinel stores it that way). Images are never sent back:
-- the archive already has them, and they reach this gateway by DICOM, not by the REST API.
--
-- 'CLINICPACS' is the name of the clinic archive in "DicomModalities" of the gateway
-- configuration. Keep the two names the same.
function OnStoredInstance(instanceId, tags, metadata, origin)
   if origin['RequestOrigin'] == 'RestApi' and tags['Modality'] == 'DOC' then
      SendToModality(instanceId, 'CLINICPACS')
   end
end
