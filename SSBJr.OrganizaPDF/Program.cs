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

            var mlContext = new MLContext(seed: 0);

            var dadosTreino = CarregarTreino(arquivoTreino);
            var treinoData = mlContext.Data.LoadFromEnumerable(dadosTreino);

            // Pipeline ML.NET simplificado e corrigido
            var pipeline = mlContext.Transforms.Text.FeaturizeText("Features", nameof(Documento.Texto))
                .Append(mlContext.Transforms.Conversion.MapValueToKey("Label", nameof(Documento.Categoria)))
                .Append(mlContext.MulticlassClassification.Trainers.SdcaMaximumEntropy("Label", "Features"))
                .Append(mlContext.Transforms.Conversion.MapKeyToValue("PredictedLabel"));

            Console.WriteLine("Treinando modelo...");
            var modelo = pipeline.Fit(treinoData);
            
            var engine = mlContext.Model.CreatePredictionEngine<Documento, PredicaoDetalhada>(modelo);

            // Obter categorias do modelo treinado
            var transformedData = modelo.Transform(treinoData);
            var labelColumn = transformedData.Schema["Label"];
            var labelBuffer = new VBuffer<ReadOnlyMemory<char>>();
            labelColumn.GetKeyValues(ref labelBuffer);
            var categorias = labelBuffer.DenseValues().Select(x => x.ToString()).ToArray();

            var arquivos = Directory.GetFiles(pastaOrigem, "*.pdf", SearchOption.AllDirectories);
            Console.WriteLine($"Encontrados {arquivos.Length} arquivos PDF para classificar.");

            foreach (var arquivo in arquivos)
            {
                try
                {
                    Console.WriteLine($"\nProcessando: {Path.GetFileName(arquivo)}");
                    
                    string texto = ExtrairTextoPDFGrande(arquivo, maxPaginas);
                    texto = NormalizarTexto(texto);

                    if (string.IsNullOrWhiteSpace(texto))
                    {
                        Console.WriteLine("⚠️ Texto vazio extraído do PDF. Movendo para pasta 'Outros'.");
                        MoverArquivo(arquivo, pastaDestino, "Outros");
                        continue;
                    }

                    var pred = engine.Predict(new Documento(texto, ""));
                    string categoria = pred.PredictedLabel ?? "Outros";

                    MoverArquivo(arquivo, pastaDestino, categoria);

                    Console.WriteLine($"PDF: {Path.GetFileName(arquivo)}");
                    Console.WriteLine($"Categoria Prevista: {categoria}");
                    Console.WriteLine("Probabilidades por categoria:");
                    for (int i = 0; i < pred.Score.Length && i < categorias.Length; i++)
                    {
                        Console.WriteLine($"  {categorias[i]}: {pred.Score[i]:P2}");
                    }
                }
                catch (Exception ex)
                {
                    Console.WriteLine($"❌ Erro ao processar {Path.GetFileName(arquivo)}: {ex.Message}");
                    // Move arquivo problemático para pasta "Erro"
                    MoverArquivo(arquivo, pastaDestino, "Erro");
                }
            }

            Console.WriteLine("\n✅ Organização concluída!");
        }

        private static void MoverArquivo(string arquivoOrigem, string pastaDestino, string categoria)
        {
            string destino = Path.Combine(pastaDestino, categoria);
            Directory.CreateDirectory(destino);
            string destinoArquivo = Path.Combine(destino, Path.GetFileName(arquivoOrigem));
            
            // Evita sobrescrever arquivos com o mesmo nome
            int contador = 1;
            string nomeBase = Path.GetFileNameWithoutExtension(arquivoOrigem);
            string extensao = Path.GetExtension(arquivoOrigem);
            
            while (File.Exists(destinoArquivo))
            {
                string novoNome = $"{nomeBase}_{contador}{extensao}";
                destinoArquivo = Path.Combine(destino, novoNome);
                contador++;
            }
            
            File.Copy(arquivoOrigem, destinoArquivo, false);
        }

        private static string ExtrairTextoPDFGrande(string caminhoPdf, int maxPaginas = 50)
        {
            FileInfo fi = new FileInfo(caminhoPdf);

            if (fi.Length < 2_000_000_000) // Menor que 2 GB
            {
                try
                {
                    using var pdf = PdfDocument.Open(caminhoPdf);
                    using var writer = new StringWriter();
                    int count = 0;
                    foreach (var pagina in pdf.GetPages())
                    {
                        if (!string.IsNullOrWhiteSpace(pagina.Text))
                        {
                            writer.WriteLine(pagina.Text);
                        }
                        count++;
                        if (count >= maxPaginas) break;
                    }
                    return writer.ToString();
                }
                catch (Exception ex)
                {
                    Console.WriteLine($"⚠️ Erro ao extrair texto com PdfPig: {ex.Message}. Tentando método alternativo...");
                    return ExtrairTextoPDFParcial(caminhoPdf, 50_000_000);
                }
            }
            else
            {
                return ExtrairTextoPDFParcial(caminhoPdf, 50_000_000);
            }
        }

        private static string ExtrairTextoPDFParcial(string caminhoPdf, int maxBytes)
        {
            using FileStream fs = new FileStream(caminhoPdf, FileMode.Open, FileAccess.Read);
            byte[] buffer = new byte[Math.Min(maxBytes, (int)fs.Length)];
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
            var documentos = JsonSerializer.Deserialize<List<Documento>>(fs, options) ?? new List<Documento>();
            
            Console.WriteLine($"Carregados {documentos.Count} documentos de treino.");
            var categorias = documentos.Select(d => d.Categoria).Distinct().ToList();
            Console.WriteLine($"Categorias disponíveis: {string.Join(", ", categorias)}");
            
            return documentos;
        }

        private static string NormalizarTexto(string texto)
        {
            if (string.IsNullOrWhiteSpace(texto)) return "";
            
            texto = texto.ToLowerInvariant();
            texto = Regex.Replace(texto, @"[^\p{L}\p{N}\s]", " ");
            texto = Regex.Replace(texto, @"\s+", " "); // Remove espaços múltiplos
            return texto.Trim();
        }
    }

    class Program
    {
        static void Main()
        {
            try
            {
                string configPath = "appsettings.json";
                if (!File.Exists(configPath))
                {
                    Console.WriteLine("Erro: arquivo appsettings.json não encontrado.");
                    Console.WriteLine("Criando exemplo de appsettings.json...");
                    
                    var exemploConfig = new
                    {
                        PastaOrigem = "C:\\PDFs",
                        PastaDestino = "C:\\PDFsOrganizados",
                        ArquivoTreino = "Treino.json"
                    };
                    
                    string exemploJson = JsonSerializer.Serialize(exemploConfig, new JsonSerializerOptions { WriteIndented = true });
                    File.WriteAllText(configPath, exemploJson);
                    Console.WriteLine("Arquivo appsettings.json criado. Configure os caminhos corretos e execute novamente.");
                    return;
                }

                // Lê configuração
                var json = File.ReadAllText(configPath);
                var config = JsonSerializer.Deserialize<Dictionary<string, string>>(json);

                if (config == null ||
                    !config.TryGetValue("PastaOrigem", out string? pastaOrigem) ||
                    !config.TryGetValue("PastaDestino", out string? pastaDestino) ||
                    !config.TryGetValue("ArquivoTreino", out string? arquivoTreino))
                {
                    Console.WriteLine("Erro: parâmetros obrigatórios não encontrados no appsettings.json.");
                    Console.WriteLine("Exemplo:");
                    Console.WriteLine("{ \"PastaOrigem\": \"C:\\\\PDFs\", \"PastaDestino\": \"C:\\\\PDFsOrganizados\", \"ArquivoTreino\": \"Treino.json\" }");
                    return;
                }

                // Validação dos caminhos
                if (!Directory.Exists(pastaOrigem))
                {
                    Console.WriteLine($"Erro: Pasta de origem não encontrada: {pastaOrigem}");
                    return;
                }

                if (!File.Exists(arquivoTreino))
                {
                    Console.WriteLine($"Erro: Arquivo de treino não encontrado: {arquivoTreino}");
                    return;
                }

                Console.WriteLine("=== Organizador de PDFs com ML.NET ===");
                Console.WriteLine($"Origem: {pastaOrigem}");
                Console.WriteLine($"Destino: {pastaDestino}");
                Console.WriteLine($"Treino: {arquivoTreino}");
                Console.WriteLine();

                Organizador.Executar(pastaOrigem, pastaDestino, arquivoTreino, maxPaginas: 50);
            }
            catch (Exception ex)
            {
                Console.WriteLine($"❌ Erro geral: {ex.Message}");
                if (ex.InnerException != null)
                {
                    Console.WriteLine($"Detalhes: {ex.InnerException.Message}");
                }
            }
        }
    }
}
