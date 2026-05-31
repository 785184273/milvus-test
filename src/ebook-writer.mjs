import dotenv from 'dotenv';
import path from 'path';
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { EPubLoader } from "@langchain/community/document_loaders/fs/epub";
import { OpenAIEmbeddings } from "@langchain/openai";
import { MilvusClient, DataType, IndexType, MetricType } from "@zilliz/milvus2-sdk-node";

const __dirname = import.meta.dirname;

dotenv.config({ path: path.resolve(__dirname, '../.env') });

/**
 * 读取 epub 文件
 */
const EPUB_FILE = '../天龙八部.epub';

/**
 * 集合名称
 */
const COLLECTION_NAME = 'ebook_collection';

/**
 * 向量维度
 */
const VECTOR_DIMENSION = 1024;

/**
 * 分块大小
 */
const CHUNK_SIZE = 500;

/**
 * 分块重叠大小
 */
const CHUNK_OVERLAP = 50;

/**
 * 获取书名
 */
const book_name = path.parse(EPUB_FILE).name;

/**
 * 初始化 OpenAI embeddings
 */
const embeddings = new OpenAIEmbeddings({
  model: process.env.OPEN_AI_EMBEDDING_MODEL,
  apiKey: process.env.OPEN_AI_API_KEY,
  configuration: {
    baseURL: process.env.OPEN_AI_BASE_URL,
  },
  dimensions: VECTOR_DIMENSION, 
});

/**
 * 初始化 Milvus client
 */
const client = new MilvusClient({
  address: 'localhost:19530',
});

/**
 * 集合模式
 */
const schema = [
  {
    name: 'id',
    data_type: DataType.Int64,
    is_primary_key: true,
    autoID: true
  },
  {
    name: 'book_id',
    data_type: DataType.VarChar,
    max_length: 100
  },
  {
    name: 'book_name',
    data_type: DataType.VarChar,
    max_length: 200
  },
  {
    name: 'chapter_num',
    data_type: DataType.Int32
  },
  {
    name: 'index',
    data_type: DataType.Int32
  },
  {
    name: 'content',
    data_type: DataType.VarChar,
    max_length: 20000
  },
  {
    name: 'vector',
    data_type: DataType.FloatVector,
    dim: VECTOR_DIMENSION
  }
]

/**
 * 获取向量
 * @param {string} text 
 * @returns 
 */
const getVector = async (text) => {
  return await embeddings.embedQuery(text)
}

/**
 * 批量插入数据
 * @param {string[]} chunks
 * @param {number} bookId 
 * @param {number} chapterNum 章节数
 */
const insertChunkBatch = async (chunks, bookId, chapterNum) => {
  try {
    const insertData = await Promise.all(
      chunks.map(async (chunk, index) => {
        const vector = await getVector(chunk)
        return {
          book_id: bookId,
          book_name,
          chapter_num: chapterNum,
          index,
          content: chunk,
          vector
        }
      })
    );
  
    const result = await client.insert({
      collection_name: COLLECTION_NAME,
      fields_data: insertData
    });
    return +result.insert_cnt || 0;
  } catch (err) {
    console.error(err)
  }
}

/**
 * 加载 EPUB 文件并进行流式处理（边处理边插入）
 * @param {number} bookId 
 */
const loadAndProcessEPUbStreaming = async (bookId) => {
  /**
   * 加载 epub 文件
   */
  const loader = new EPubLoader(
    path.resolve(__dirname, EPUB_FILE),
    {
      splitChapters: true // 按照章节拆分
    }
  );
  const documents = await loader.load();

  console.log('加载 epub 文件完成...');
  console.log(`✓ 加载完成，共 ${documents.length} 个章节\n`)

  /**
   * 分割 epub 文件
   */
  const splitter = new RecursiveCharacterTextSplitter({
    chunkSize: CHUNK_SIZE, // 分块大小
    chunkOverlap: CHUNK_OVERLAP, // 分块重叠大小
  });

  let totalInserted = 0; // 总共插入数据条数

  for (let chapterIndex = 0; chapterIndex < documents.length; ++chapterIndex) {
    const document = documents[chapterIndex];
    const pageContent = document.pageContent;

    console.log(`处理第 ${chapterIndex + 1}/${documents.length} 章...`);
    const chunks = await splitter.splitText(pageContent);
    console.log(`第 ${chapterIndex + 1} 章，拆分为 ${chunks.length} 个片段`);

    if (!chunks.length) {
      // 空章节跳过当前循环
      continue;
    }

    console.log(`开始插入第${chapterIndex + 1}章节`)
    const insertedNum = await insertChunkBatch(chunks, bookId, chapterIndex + 1);
    totalInserted += insertedNum;
    console.log(` ✓ 已插入 ${insertedNum} 条记录（累计: ${totalInserted}）\n`);
  }
  console.log(`\n总共插入 ${totalInserted} 条记录\n`);
  return totalInserted;
}


/**
 * 确保集合是否存在
 * @param {number} bookId
 */
const ensureCollection = async (bookId) => {
  try {
    const exists = await client.hasCollection({
      collection_name: COLLECTION_NAME
    })
    // 如果集合不存在则创建集合
    if (!exists.value) {
      console.log('创建集合')
      await client.createCollection({
        collection_name: COLLECTION_NAME,
        fields: schema
      })
      console.log(' ✓ 集合创建成功')
      
      console.log('创建索引')
      // 创建索引
      await client.createIndex({
        collection_name: COLLECTION_NAME,
        field_name: 'vector',
        index_type: IndexType.IVF_FLAT, // 索引类型
        metric_type: MetricType.COSINE // 余弦相似度
      })
      console.log(' ✓ 索引创建成功')
    }

    // 加载集合
    console.log('加载集合')
    await client.loadCollection({
      collection_name: COLLECTION_NAME
    })
    console.log(' ✓ 集合加载成功')
  } catch (err) {
    console.log(err)
  }
}

const main = async () => {

  try {
    console.log('=='.repeat(10));
    console.log('电子书处理程序启动...');
    console.log('书名: ', book_name);
    console.log('=='.repeat(10));
  
    console.log('连接 Milvus...');
  
    await client.connectPromise;
    console.log('✓ 连接成功');
  
    const bookId = 1;
  
    // 创建集合
    await ensureCollection(bookId);
  
    // 加载和处理EPUB文件
    await loadAndProcessEPUbStreaming(bookId);
  
    console.log('='.repeat(80));
    console.log('处理完成！');
    console.log('='.repeat(80));
  } catch (err) {
    console.error(err.message)
    console.error(err.stack)
    process.exit(1)
  }
};

main();