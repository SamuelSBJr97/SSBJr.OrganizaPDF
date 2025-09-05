using System;
using System.IO;
using System.Linq;
using System.Collections.Generic;
using System.Text.Json;
using System.Text.RegularExpressions;
using Microsoft.ML;
using Microsoft.ML.Data;
using UglyToad.PdfPig;

namespace SSBJr.OrganizaPDF
{
    public record Documento(string Texto, string Categoria);

    public class PredicaoDetalhada
    {
        [ColumnName("PredictedLabel")]
        public string PredictedLabel { get; set; } = "";

        public float[] Score { get; set; } = Array.Empty<float>();
    }

    public class Organizador
    {
        public static void Executar(string pastaOrigem, string pastaDestino, string arquivoTreino, int maxPaginas = 50)
        {
            Directory.CreateDirectory(pastaDestino);

            var mlContext = new MLContext();

            // 🔹 Carregar dados de treino do JSON
            var dadosTreino = CarregarTreino(arquivoTreino);

            var treinoData = mlContext.Data.LoadFromEnumerable(dadosTreino);

            var pipeline = mlContext.Transforms.Text.FeaturizeText("Features", nameof(Documento.Texto))
                .Append(mlContext.Transforms.Conversion.MapValueToKey("Label", nameof(Documento.Categoria)))
                .Append(mlContext.MulticlassClassification.Trainers.SdcaMaximumEntropy())
                .Append(mlContext.Transforms.Conversion.MapKeyToValue("PredictedLabel"));

            var modelo = pipeline.Fit(treinoData);

            var engine = mlContext.Model.CreatePredictionEngine<Documento, PredicaoDetalhada>(modelo);

            // Obter mapeamento de índices para categorias
            var labelBuffer = new VBuffer<ReadOnlyMemory<char>>();
            var transformed = pipeline.Fit(treinoData).Transform(treinoData);
            var labelColumn = transformed.Schema["Label"];
            labelColumn.GetKeyValues(ref labelBuffer);
            var categorias = labelBuffer.DenseValues().Select(x => x.ToString()).ToArray();

            var arquivos = Directory.GetFiles(pastaOrigem, "*.pdf", SearchOption.AllDirectories);

            foreach (var arquivo in arquivos)
            {
                string texto = ExtrairTextoPDFGrande(arquivo, maxPaginas);
                texto = NormalizarTexto(texto);

                var pred = engine.Predict(new Documento(texto, ""));
                string categoria = pred.PredictedLabel ?? "Outros";

                string destino = Path.Combine(pastaDestino, categoria);
                Directory.CreateDirectory(destino);
                string destinoArquivo = Path.Combine(destino, Path.GetFileName(arquivo));
                File.Copy(arquivo, destinoArquivo, true);

                // 🔹 Output detalhado
                Console.WriteLine($"\nPDF: {Path.GetFileName(arquivo)}");
                Console.WriteLine($"Categoria Prevista: {categoria}");
                Console.WriteLine("Probabilidades por categoria:");
                for (int i = 0; i < pred.Score.Length && i < categorias.Length; i++)
                {
                    Console.WriteLine($"  {categorias[i]}: {pred.Score[i]:F4}");
                }
            }

            Console.WriteLine("\n✅ Organização concluída com classificação bilíngue e PDFs grandes!");
        }

        // Extrai texto de PDFs grandes, até maxPaginas (padrão 50)
        private static string ExtrairTextoPDFGrande(string caminhoPdf, int maxPaginas = 50)
        {
            using var pdf = PdfDocument.Open(caminhoPdf);
            using var writer = new StringWriter();

            int count = 0;
            foreach (var pagina in pdf.GetPages())
            {
                writer.WriteLine(pagina.Text);
                count++;
                if (count >= maxPaginas) break;
            }

            return writer.ToString();
        }

        private static List<Documento> CarregarTreino(string arquivoJson)
        {
            if (!File.Exists(arquivoJson))
                throw new FileNotFoundException($"Arquivo de treino não encontrado: {arquivoJson}");

            using FileStream fs = File.OpenRead(arquivoJson);
            var options = new JsonSerializerOptions { PropertyNameCaseInsensitive = true };
            return JsonSerializer.Deserialize<List<Documento>>(fs, options) ?? new List<Documento>();
        }

        private static string NormalizarTexto(string texto)
        {
            texto = texto.ToLowerInvariant();
            texto = Regex.Replace(texto, @"[^\p{L}\p{N}\s]", " ");
            return texto;
        }
    }

    class Program
    {
        static void Main()
        {
            string pastaOrigem = @"E:\Livros";
            string pastaDestino = @"E:\Livros\Organizados";
            string arquivoTreino = @"Treino.json";

            // maxPaginas limita leitura de PDFs grandes
            Organizador.Executar(pastaOrigem, pastaDestino, arquivoTreino, maxPaginas: 50);
        }
    }
}
