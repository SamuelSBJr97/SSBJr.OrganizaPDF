using System;
using System.IO;
using System.Linq;
using System.Collections.Generic;
using System.Text.Json;
using System.Text.RegularExpressions;
using Microsoft.ML;
using Microsoft.ML.Data;
using UglyToad.PdfPig;
using Microsoft.Extensions.Configuration;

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

            var dadosTreino = CarregarTreino(arquivoTreino);
            var treinoData = mlContext.Data.LoadFromEnumerable(dadosTreino);

            var pipeline = mlContext.Transforms.Text.FeaturizeText("Features", nameof(Documento.Texto))
                .Append(mlContext.Transforms.Conversion.MapValueToKey("Label", nameof(Documento.Categoria)))
                .Append(mlContext.MulticlassClassification.Trainers.SdcaMaximumEntropy())
                .Append(mlContext.Transforms.Conversion.MapKeyToValue("PredictedLabel"));

            var modelo = pipeline.Fit(treinoData);
            var engine = mlContext.Model.CreatePredictionEngine<Documento, PredicaoDetalhada>(modelo);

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

                Console.WriteLine($"\nPDF: {Path.GetFileName(arquivo)}");
                Console.WriteLine($"Categoria Prevista: {categoria}");
                Console.WriteLine("Probabilidades por categoria:");
                for (int i = 0; i < pred.Score.Length && i < categorias.Length; i++)
                {
                    Console.WriteLine($"  {categorias[i]}: {pred.Score[i]:F4}");
                }
            }

            Console.WriteLine("\n✅ Organização concluída!");
        }

        private static string ExtrairTextoPDFGrande(string caminhoPdf, int maxPaginas = 50)
        {
            FileInfo fi = new FileInfo(caminhoPdf);

            if (fi.Length < 2_000_000_000) // Menor que 2 GB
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
            else
            {
                return ExtrairTextoPDFParcial(caminhoPdf, 50_000_000);
            }
        }

        private static string ExtrairTextoPDFParcial(string caminhoPdf, int maxBytes)
        {
            using FileStream fs = new FileStream(caminhoPdf, FileMode.Open, FileAccess.Read);
            byte[] buffer = new byte[Math.Min(maxBytes, fs.Length)];
            fs.Read(buffer, 0, buffer.Length);

            string textoBruto = System.Text.Encoding.UTF8.GetString(buffer);
            textoBruto = Regex.Replace(textoBruto, @"[^\p{L}\p{N}\s]", " ");
            textoBruto = textoBruto.ToLowerInvariant();

            return textoBruto;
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
            // 🔹 Configuração via appsettings.json
            var config = new ConfigurationBuilder()
                .SetBasePath(Directory.GetCurrentDirectory())
                .AddJsonFile("appsettings.json", optional: false, reloadOnChange: true)
                .Build();

            var arquivoJson = "appsettings.json";

            if (!File.Exists(arquivoJson))
                throw new FileNotFoundException($"Arquivo de treino não encontrado: {arquivoJson}");

            using FileStream fs = File.OpenRead(arquivoJson);
            var options = new JsonSerializerOptions { PropertyNameCaseInsensitive = true };

            string pastaOrigem = config["PastaOrigem"];
            string pastaDestino = config["PastaDestino"];
            string arquivoTreino = config["ArquivoTreino"];

            if (string.IsNullOrWhiteSpace(pastaOrigem) ||
                string.IsNullOrWhiteSpace(pastaDestino) ||
                string.IsNullOrWhiteSpace(arquivoTreino))
            {
                Console.WriteLine("Erro: parâmetros obrigatórios não encontrados no appsettings.json.");
                Console.WriteLine("Exemplo de appsettings.json:");
                Console.WriteLine("{");
                Console.WriteLine(@"  ""PastaOrigem"": ""C:\\PDFs"",");
                Console.WriteLine(@"  ""PastaDestino"": ""C:\\PDFsOrganizados"",");
                Console.WriteLine(@"  ""ArquivoTreino"": ""Treino.json""");
                Console.WriteLine("}");
                return;
            }

            Console.WriteLine($"Origem: {pastaOrigem}");
            Console.WriteLine($"Destino: {pastaDestino}");
            Console.WriteLine($"Treino: {arquivoTreino}");

            Organizador.Executar(pastaOrigem, pastaDestino, arquivoTreino, maxPaginas: 100);
        }
    }
}
