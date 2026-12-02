# Teje el blog y lo sube a RPubs.   Uso (desde la raíz del repositorio):  Rscript blog/publicar.R
# También se puede abrir blog/blog_trabajo3.Rmd en RStudio, pulsar "Knit" y luego "Publish" > RPubs.
# Antes de tejer: python reporte/ensamblar.py   (regenera el .Rmd desde reporte/partes/ y app/enlaces.yaml)

rmd  <- "blog/blog_trabajo3.Rmd"
html <- rmarkdown::render(rmd, quiet = TRUE)
cat("HTML generado:", html, "-", round(file.size(html) / 1e6, 1), "MB\n")

titulo <- "Sistema inteligente para una empresa de transporte: redes neuronales para demanda, conducción distractiva y recomendación"
id_archivo <- "blog/rpubs_id.txt"                      # se guarda para actualizar la misma entrada en lugar de crear otra
id <- if (file.exists(id_archivo)) readLines(id_archivo, warn = FALSE)[1] else NULL
res <- rsconnect::rpubsUpload(title = titulo, contentFile = html, originalDoc = rmd, id = id)
if (!is.null(res$id)) writeLines(res$id, id_archivo)
cat("Abre este enlace para iniciar sesión en RPubs y confirmar la publicación:\n", res$continueUrl, "\n")
if (interactive()) utils::browseURL(res$continueUrl)
